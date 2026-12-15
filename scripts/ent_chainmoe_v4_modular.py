"""
ent_chainmoe_v4_modular.py -- Modular V4 zero-forget SpecialistRegistry over a frozen
ModernBERT-base + ChainMoE checkpoint, fed directly from ClickHouse (idslab_ml.flows).

Workflow:
  1. Load a frozen ModernBERT + ChainMoE checkpoint (v2 or v3).
  2. Extract 768-dim pooled embeddings + base mixed probabilities ONCE for training,
     clean held-out calibration benign (cal_benign), and test captures.
  3. Fit independent ~100K-param SpecialistHead plugins for any requested attack families
     (including newly ingested entSim_1M_10to1 / entSim_C2_all) in < 2 min with zero
     forgetting of existing heads.
  4. Save each specialist as an isolated <name>.pt + <name>.json plugin.
  5. Evaluate Base vs Modular V4 vs Modular V4 + Causal C2 Session Aggregation on test.

Usage (on 10.0.12.30):
  python3 ent_chainmoe_v4_modular.py \
    --ckpt ent/results/entTLS1_chainMoE_v3_modernbert_c2_exp80.checkpoint \
    --out ent/results/entTLS1_chainMoE_v4_modular.json \
    --train ent/entSim_1M_10to1/span ent/entSim_C2_all/span ent/entA/span ... \
    --test ent/entTLS1/span ent/entTLS1/erspan \
    --add-specialists c2_tasking_beacon exfiltration exploitation lateral_movement
"""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import ent_chainmoe as CM
import ent_chainmoe_v2 as V2
import ent_moe_true as M
import train_from_clickhouse as TCH
from chainv2_moe.model import CLASSES
from chainv2_moe.registry import SpecialistRegistry, aggregate_c2_session_scores
from edr_experiment import gpu_guard


@torch.no_grad()
def extract_embeddings_and_probs(model, tok, df, drop, device, batch_size=256):
    """Run frozen encoder once; return (embeddings [N, H], base_probs [N, C])."""
    texts = B.texts(df, drop)
    embs_out, probs_out = [], []
    for s in range(0, len(texts), batch_size):
        enc = tok(
            texts[s:s + batch_size],
            padding=True,
            truncation=True,
            max_length=B.MAXLEN,
            return_tensors="pt",
        ).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            pooled = model.enc(**enc).last_hidden_state[:, 0]
            logits, _, _ = model.head(pooled)
        embs_out.append(pooled.float().cpu().numpy())
        probs_out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(embs_out, axis=0), np.concatenate(probs_out, axis=0)


def summarize_predictions(name, df, flag, pred_fam):
    fam = df["family"].to_numpy()
    is_ben = fam == "benign"
    far = float(flag[is_ben].mean()) if is_ben.any() else 0.0
    per_fam = {}
    for f in sorted(set(fam) - {"benign"}):
        m = fam == f
        per_fam[f] = {
            "n": int(m.sum()),
            "recall": round(float(flag[m].mean()), 4),
            "class_recall": round(float((flag[m] & (pred_fam[m] == f)).mean()), 4),
        }
    mean_rec = float(np.mean([v["recall"] for v in per_fam.values()])) if per_fam else 0.0
    macro_f1 = M.macro_f1(fam, np.where(flag, pred_fam, "benign"), list(CLASSES))
    tp = int((flag & ~is_ben).sum())
    fp = int((flag & is_ben).sum())
    fn = int((~flag & ~is_ben).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    bin_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "set": name,
        "n": int(len(df)),
        "far": round(far, 4),
        "mean_recall": round(mean_rec, 4),
        "macro_f1": macro_f1,
        "binary_f1": {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(bin_f1, 4)},
        "recall": per_fam,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--extra-attack-caps", nargs="*", default=[])
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--add-specialists", nargs="+", default=["c2_tasking_beacon", "exfiltration", "exploitation", "lateral_movement"])
    ap.add_argument("--plugin-dir", type=Path, default=None)
    ap.add_argument("--benign-neg-cap", type=int, default=80000)
    ap.add_argument("--spec-q", type=float, default=0.9985)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--c2-window-s", type=float, default=600.0)
    ap.add_argument("--c2-min-hits", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    TCH.check_partitions(args.train, args.test)
    gpu_guard()
    TCH.connect()

    policy = json.loads((args.ckpt / "policy.json").read_text())
    use_long = bool(policy.get("long", True))
    if use_long:
        B.LONG = True
        B.MAXLEN = int(policy.get("maxlen", 384))
    drop = tuple(policy.get("drop", []))
    g_thr = float(policy["global_threshold"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    model = CM.EncoderChainMoE(policy["encoder"]).to(device)
    model.load_state_dict(torch.load(args.ckpt / "weights.pt", map_location=device, weights_only=True))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    provenance = {}
    tr = V2.load_from_clickhouse(args.train, provenance, use_long=use_long)
    fit, cal = B.holdout_split(tr, args.seed)
    del tr
    gc.collect()

    if args.extra_attack_caps:
        extra_att = V2.load_extra_attack_captures(args.extra_attack_caps, use_long=use_long)
        if len(extra_att):
            fit = pd.concat([fit, extra_att], ignore_index=True)
            del extra_att
            gc.collect()

    cb = cal[cal["family"] == "benign"].reset_index(drop=True)
    if "edr_seen" in cb.columns and "capture" in cb.columns:
        cap_edr = cb.groupby("capture")["edr_seen"].mean()
        healthy = cap_edr[cap_edr >= 0.05].index.tolist()
        if healthy:
            cb = cb[cb["capture"].isin(healthy)].reset_index(drop=True)
    del cal
    gc.collect()

    rng = np.random.default_rng(args.seed)
    fit_ben = fit[fit["family"] == "benign"]
    if len(fit_ben) > args.benign_neg_cap:
        fit_ben = fit_ben.iloc[rng.choice(len(fit_ben), args.benign_neg_cap, replace=False)]
    fit_att = fit[fit["family"] != "benign"]
    fit_sub = pd.concat([fit_ben, fit_att], ignore_index=True)
    del fit, fit_ben, fit_att
    gc.collect()

    print(f"V4_EXTRACTING fit={len(fit_sub)} cal_benign={len(cb)}", flush=True)
    emb_fit, _ = extract_embeddings_and_probs(model, tok, fit_sub, drop, device)
    emb_cal, _ = extract_embeddings_and_probs(model, tok, cb, drop, device)
    fit_fams = fit_sub["family"].to_numpy()
    del fit_sub, cb
    gc.collect()

    plugin_dir = args.plugin_dir or args.out.with_suffix(".specialists")
    if plugin_dir.exists() and list(plugin_dir.glob("*.json")):
        reg = SpecialistRegistry.load_dir(plugin_dir, device=device)
        print(f"V4_LOADED_EXISTING_PLUGINS {reg.names()}", flush=True)
    else:
        reg = SpecialistRegistry(hidden_size=emb_fit.shape[1], width=128, device=device)

    for fam in args.add_specialists:
        m_pos = fit_fams == fam
        m_neg = ~m_pos
        if not m_pos.any():
            print(f"V4_SKIP {fam}: 0 positive rows", flush=True)
            continue
        info = reg.fit_specialist(
            fam,
            emb_fit[m_pos],
            emb_fit[m_neg],
            emb_cal,
            family=fam,
            cal_q=args.spec_q,
            epochs=args.epochs,
            seed=args.seed,
        )
        reg.save_specialist(plugin_dir, fam)
        print(f"V4_PLUGIN_SAVED {fam} -> {info}", flush=True)

    del emb_fit, emb_cal
    gc.collect()

    results = []
    for tc in args.test:
        tdf = V2.load_from_clickhouse([tc], provenance, use_long=use_long)
        emb_t, probs_t = extract_embeddings_and_probs(model, tok, tdf, drop, device)
        flag_v4, pred_v4, spec_scores, _ = reg.predict(emb_t, base_probs=probs_t, global_thr=g_thr)
        rep_v4 = summarize_predictions(f"{tc}|modular_v4", tdf, flag_v4, pred_v4)
        results.append(rep_v4)
        print("V4_RESULT", rep_v4["set"], "FAR", rep_v4["far"], "mr", rep_v4["mean_recall"], "mF1", rep_v4["macro_f1"], {k: v["recall"] for k, v in rep_v4["recall"].items()}, flush=True)

        if "c2_tasking_beacon" in spec_scores and {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START"}.issubset(tdf.columns):
            agg_scores = dict(spec_scores)
            agg_scores["c2_tasking_beacon"] = aggregate_c2_session_scores(
                tdf["IPV4_SRC_ADDR"].to_numpy(),
                tdf["IPV4_DST_ADDR"].to_numpy(),
                tdf["FLOW_START"].to_numpy(),
                spec_scores["c2_tasking_beacon"],
                reg.thresholds["c2_tasking_beacon"],
                window_s=args.c2_window_s,
                min_hits=args.c2_min_hits,
            )
            flag_s, pred_s, _, _ = reg.predict(emb_t, base_probs=probs_t, global_thr=g_thr, spec_scores_override=agg_scores)
            rep_s = summarize_predictions(f"{tc}|modular_v4_c2sess", tdf, flag_s, pred_s)
            results.append(rep_s)
            print("V4_SESS_RESULT", rep_s["set"], "FAR", rep_s["far"], "mr", rep_s["mean_recall"], "mF1", rep_s["macro_f1"], {k: v["recall"] for k, v in rep_s["recall"].items()}, flush=True)

        del tdf, emb_t, probs_t
        gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "base_checkpoint": str(args.ckpt),
        "plugin_dir": str(plugin_dir),
        "specialists": reg.meta,
        "results": results,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
