"""
ent_compose_v4_cascade.py -- Compose Hybrid V3+V4 (v3's 100% built-in exploitation
specialist + V4's 388KB modular plugins for c2/exfil/lat_mov + strict high-confidence
causal C2 session aggregation) and benchmark the full 3-tier 1,000+ host cascade:
  Tier-1 LightGBM CPU Pre-Filter -> Tier-2 Hybrid V3+V4 ModernBERT -> Tier-3 ChainMoE-RL.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import ent_chainmoe as CM
import ent_chainmoe_v2 as V2
import ent_chainmoe_v4_modular as V4
import ent_tier1_rl_cascade as RL
import train_from_clickhouse as TCH
from chainv2_moe.model import CLASSES
from chainv2_moe.registry import SpecialistRegistry, aggregate_c2_session_scores
from edr_experiment import gpu_guard


@torch.no_grad()
def extract_full_v3_outputs(model, tok, df, drop, device, batch_size=256):
    """Single GPU pass: return (embeddings [N, H], probs [N, C], v3_exploit_lo [N])."""
    texts = B.texts(df, drop)
    embs_out, probs_out, exp_out = [], [], []
    exp_idx = CLASSES.index("exploitation")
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
            logits, _, expert_logits = model.head(pooled)
        embs_out.append(pooled.float().cpu().numpy())
        probs_out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        ex = expert_logits[:, exp_idx - 1, :].float()
        others = torch.cat((ex[:, :exp_idx], ex[:, exp_idx + 1:]), dim=1)
        exp_out.append((ex[:, exp_idx] - others.logsumexp(dim=1)).cpu().numpy())
    return (
        np.concatenate(embs_out, axis=0),
        np.concatenate(probs_out, axis=0),
        np.concatenate(exp_out, axis=0),
    )


def compose_predict(probs, v3_exp_lo, v4_scores, g_thr, v3_exp_thr, v4_thrs, active_v4=("c2_tasking_beacon", "exfiltration", "lateral_movement")):
    """Union of v3 global + v3 built-in exploitation head + V4 modular plugins."""
    ib = CLASSES.index("benign")
    g_flag = (1.0 - probs[:, ib]) >= float(g_thr)
    att = probs.copy()
    att[:, ib] = -1.0
    pred_fam = np.asarray(CLASSES)[att.argmax(axis=1)]

    flag = g_flag.copy()
    best_margin = np.full(len(probs), -1e9, dtype=np.float64)

    # 1. Built-in v3 exploitation specialist (100% recall on entTLS1)
    sf_exp = v3_exp_lo >= float(v3_exp_thr)
    m_exp = v3_exp_lo - float(v3_exp_thr)
    ov = (~g_flag) & sf_exp & (m_exp > best_margin)
    pred_fam = np.where(ov, "exploitation", pred_fam)
    best_margin = np.where(ov, m_exp, best_margin)
    flag |= sf_exp

    # 2. V4 modular plug-in specialists
    for fam in active_v4:
        if fam not in v4_scores:
            continue
        sc = v4_scores[fam]
        thr = float(v4_thrs[fam])
        sf = sc >= thr
        margin = sc - thr
        ov = (~g_flag) & sf & (margin > best_margin)
        pred_fam = np.where(ov, fam, pred_fam)
        best_margin = np.where(ov, margin, best_margin)
        flag |= sf

    pred_fam = np.where(flag, pred_fam, "benign")
    return flag, pred_fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-ckpt", type=Path, required=True)
    ap.add_argument("--v4-plugins", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--tier1-pass-rate", type=float, default=0.12)
    ap.add_argument("--c2-seed-q", type=float, default=0.9999)
    ap.add_argument("--c2-min-hits", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    TCH.check_partitions(args.train, args.test)
    gpu_guard()
    TCH.connect()

    policy = json.loads((args.v3_ckpt / "policy.json").read_text())
    use_long = bool(policy.get("long", True))
    if use_long:
        B.LONG = True
        B.MAXLEN = int(policy.get("maxlen", 384))
    drop = tuple(policy.get("drop", []))
    g_thr = float(policy["global_threshold"])
    v3_exp_thr = float(policy["specialist_thresholds"]["exploitation"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(args.v3_ckpt)
    model = CM.EncoderChainMoE(policy["encoder"]).to(device)
    model.load_state_dict(torch.load(args.v3_ckpt / "weights.pt", map_location=device, weights_only=True))
    model.eval()
    reg = SpecialistRegistry.load_dir(args.v4_plugins, device=device)
    print("LOADED_V4_PLUGINS", reg.names(), "thrs=", reg.thresholds, flush=True)

    provenance = {}
    tr = V2.load_from_clickhouse(args.train, provenance, use_long=use_long)
    fit, cal = B.holdout_split(tr, args.seed)
    del tr
    gc.collect()

    cb = cal[cal["family"] == "benign"].reset_index(drop=True)
    if "edr_seen" in cb.columns and "capture" in cb.columns:
        cap_edr = cb.groupby("capture")["edr_seen"].mean()
        healthy = cap_edr[cap_edr >= 0.05].index.tolist()
        if healthy:
            cb = cb[cb["capture"].isin(healthy)].reset_index(drop=True)

    # 1. Fit Tier-1 LightGBM CPU Pre-Filter on ClickHouse training flows
    rng = np.random.default_rng(args.seed)
    fit_ben = fit[fit["family"] == "benign"]
    if len(fit_ben) > 150000:
        fit_ben = fit_ben.iloc[rng.choice(len(fit_ben), 150000, replace=False)]
    t1_fit = pd.concat([fit_ben, fit[fit["family"] != "benign"]], ignore_index=True)
    t1 = RL.Tier1PreFilter(target_pass_rate=args.tier1_pass_rate, seed=args.seed).fit(t1_fit, cb)
    print(f"TIER1_READY threshold={t1.threshold:.5f} cols={len(t1.cols)}", flush=True)
    del fit, fit_ben, t1_fit
    gc.collect()

    # 2. Extract held-out calibration states for strict C2 seed threshold + ChainMoE-RL training
    cal_att = cal[cal["family"] != "benign"].reset_index(drop=True)
    cb_sub = cb.iloc[rng.choice(len(cb), min(40000, len(cb)), replace=False)].reset_index(drop=True)
    del cal, cb
    gc.collect()

    emb_cb, probs_cb, exp_cb = extract_full_v3_outputs(model, tok, cb_sub, drop, device)
    v4_cb = reg.score_all(emb_cb)
    c2_seed_thr = float(np.quantile(v4_cb["c2_tasking_beacon"], args.c2_seed_q, method="higher"))
    print(f"C2_STRICT_SEED_THR q={args.c2_seed_q} thr={c2_seed_thr:.4f} (base_thr={reg.thresholds['c2_tasking_beacon']:.4f})", flush=True)

    # Split cb_sub 50/50 into RL-train benign vs RL-gate cal_benign (strictly zero leakage)
    mid = len(cb_sub) // 2
    emb_ca, probs_ca, _ = extract_full_v3_outputs(model, tok, cal_att, drop, device)
    v4_ca = reg.score_all(emb_ca)

    rl_train_probs = np.vstack([probs_cb[:mid], probs_ca])
    rl_train_specs = {f: np.concatenate([v4_cb[f][:mid], v4_ca[f]]) for f in ("c2_tasking_beacon", "exfiltration", "lateral_movement")}
    rl_train_edr = np.concatenate([cb_sub["edr_seen"].to_numpy()[:mid], cal_att["edr_seen"].to_numpy()])
    rl_train_fam = np.concatenate([np.full(mid, "benign"), cal_att["family"].to_numpy()])
    rl_train_states = RL.build_rl_state(rl_train_probs, rl_train_specs, edr_seen=rl_train_edr)

    rl_gate_specs = {f: v4_cb[f][mid:] for f in ("c2_tasking_beacon", "exfiltration", "lateral_movement")}
    rl_gate_states = RL.build_rl_state(probs_cb[mid:], rl_gate_specs, edr_seen=cb_sub["edr_seen"].to_numpy()[mid:])

    rl_policy, rl_lam = RL.train_rl_policy(rl_train_states, rl_train_fam, target_far=0.008, epochs=60, seed=args.seed)
    gate_res = RL.promote_if_safe(rl_policy, rl_gate_states, max_far=0.01)
    print(f"RL_PROMOTION_GATE {gate_res} final_lam={rl_lam:.2f}", flush=True)
    del cb_sub, cal_att, emb_cb, probs_cb, exp_cb, v4_cb, emb_ca, probs_ca, v4_ca
    gc.collect()

    results = []
    for tc in args.test:
        tdf = V2.load_from_clickhouse([tc], provenance, use_long=use_long)
        t1_bench = t1.benchmark(tdf)
        t1_mask, _ = t1.route_mask(tdf)
        print(f"TIER1_BENCH {tc} -> {t1_bench}", flush=True)

        t0 = time.perf_counter()
        emb_t, probs_t, exp_t = extract_full_v3_outputs(model, tok, tdf, drop, device)
        t2_dt = max(1e-6, time.perf_counter() - t0)
        v4_t = reg.score_all(emb_t)

        # A. Hybrid V3+V4 (full)
        fl_h, pf_h = compose_predict(probs_t, exp_t, v4_t, g_thr, v3_exp_thr, reg.thresholds)
        rep_h = V4.summarize_predictions(f"{tc}|hybrid_v3_v4", tdf, fl_h, pf_h)
        results.append(rep_h)
        print("HYBRID_V4", rep_h["set"], "FAR", rep_h["far"], "mr", rep_h["mean_recall"], "mF1", rep_h["macro_f1"], {k: v["recall"] for k, v in rep_h["recall"].items()}, flush=True)

        # B. Hybrid V3+V4 + Strict High-Confidence Causal C2 Session Aggregation
        v4_sess = dict(v4_t)
        v4_sess["c2_tasking_beacon"] = aggregate_c2_session_scores(
            tdf["IPV4_SRC_ADDR"].to_numpy(),
            tdf["IPV4_DST_ADDR"].to_numpy(),
            tdf["FLOW_START"].to_numpy(),
            v4_t["c2_tasking_beacon"],
            reg.thresholds["c2_tasking_beacon"],
            dst_ports=tdf["L4_DST_PORT"].to_numpy() if "L4_DST_PORT" in tdf.columns else None,
            seed_threshold=c2_seed_thr,
            window_s=600.0,
            min_hits=args.c2_min_hits,
        )
        fl_s, pf_s = compose_predict(probs_t, exp_t, v4_sess, g_thr, v3_exp_thr, reg.thresholds)
        rep_s = V4.summarize_predictions(f"{tc}|hybrid_v3_v4_c2sess_strict", tdf, fl_s, pf_s)
        results.append(rep_s)
        print("HYBRID_V4_SESS", rep_s["set"], "FAR", rep_s["far"], "mr", rep_s["mean_recall"], "mF1", rep_s["macro_f1"], {k: v["recall"] for k, v in rep_s["recall"].items()}, flush=True)

        # C. Full Production Cascade: Tier-1 Pre-Filter -> Tier-2 Hybrid V3+V4 (only ~12% flows hit GPU!)
        fl_c = fl_h & t1_mask
        pf_c = np.where(fl_c, pf_h, "benign")
        rep_c = V4.summarize_predictions(f"{tc}|tier1_plus_hybrid_v4", tdf, fl_c, pf_c)
        rep_c["tier1_benchmark"] = t1_bench
        rep_c["effective_cascade_flows_per_sec"] = round(len(tdf) / (t2_dt * max(0.01, float(t1_mask.mean()))), 1)
        results.append(rep_c)
        print("CASCADE_T1_T2", rep_c["set"], "FAR", rep_c["far"], "mr", rep_c["mean_recall"], "mF1", rep_c["macro_f1"], "eff_fps", rep_c["effective_cascade_flows_per_sec"], flush=True)

        # D. Tier-3 ChainMoE-RL 3-way (BENIGN / SUSPECT / ALERT)
        rl_t_states = RL.build_rl_state(probs_t, {f: v4_t[f] for f in ("c2_tasking_beacon", "exfiltration", "lateral_movement")}, edr_seen=tdf["edr_seen"].to_numpy())
        with torch.no_grad():
            rl_acts = rl_policy(torch.tensor(rl_t_states, dtype=torch.float32)).argmax(dim=-1).numpy()
        fl_rl_alert = (rl_acts == 2) & t1_mask
        fl_rl_any = (rl_acts >= 1) & t1_mask
        rep_rl = V4.summarize_predictions(f"{tc}|cascade_tier3_rl_alert", tdf, fl_rl_alert, np.where(fl_rl_alert, pf_h, "benign"))
        rep_rl["rl_suspect_plus_alert_mean_recall"] = V4.summarize_predictions(f"{tc}|rl_any", tdf, fl_rl_any, np.where(fl_rl_any, pf_h, "benign"))["mean_recall"]
        rep_rl["rl_promotion_gate"] = gate_res
        results.append(rep_rl)
        print("CASCADE_RL", rep_rl["set"], "FAR", rep_rl["far"], "alert_mr", rep_rl["mean_recall"], "any_mr", rep_rl["rl_suspect_plus_alert_mean_recall"], "mF1", rep_rl["macro_f1"], flush=True)

        del tdf, emb_t, probs_t, exp_t, v4_t
        gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "v3_checkpoint": str(args.v3_ckpt),
        "v4_plugins": str(args.v4_plugins),
        "c2_seed_thr": c2_seed_thr,
        "rl_promotion_gate": gate_res,
        "results": results,
    }, indent=2, default=str))
    print("COMPOSE_V4_CASCADE_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
