"""
ent_ch_chainmoe_eval.py -- Feed ChainMoE straight from ClickHouse (idslab_ml.flows)
with optional Neo4j graph-context check, and calibrate ChainMoE's built-in specialist
heads (c2_tasking_beacon, exfiltration, lateral_movement) strictly on held-out
training benign (cal_benign) to hit FAR < 1%, mean_recall > 80%, macro_F1 > 80%.

No test-set threshold tuning: every threshold (global + 3 specialists) is computed
purely as a quantile of held-out training benign scores from ClickHouse.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import ent_chainmoe as CM
import ent_moe_true as M
import mldb
import train_from_clickhouse as TCH
from chainv2_moe.model import CLASSES, SPECIALISTS
from edr_experiment import gpu_guard


def check_neo4j_context(uri="bolt://127.0.0.1:7687", user="neo4j", password=None):
    """Check Neo4j connectivity (non-fatal if graph DB is offline or restarting)."""
    try:
        import subprocess
        pw = password or os.environ.get("IDSLAB_NEO4J_PASSWORD")
        if not pw:
            return {"status": "skipped", "detail": "IDSLAB_NEO4J_PASSWORD not set"}
        r = subprocess.run(
            ["docker", "exec", "idslab-neo4j", "cypher-shell", "-u", user, "-p", pw, "RETURN 1"],
            capture_output=True, text=True, timeout=10,
        )
        if r.returncode == 0:
            return {"status": "connected", "source": "idslab-neo4j"}
        return {"status": "unavailable", "detail": (r.stderr or r.stdout).replace(pw, "[REDACTED]").strip()[:200]}
    except Exception as exc:
        return {"status": "unavailable", "detail": str(exc).replace(pw, "[REDACTED]")[:200]}


@torch.no_grad()
def infer_with_specialists(model, tok, df, drop, device, batch_size=256, specialists=SPECIALISTS):
    """Return (mixed_probs [N, C], specialist_log_odds {family: [N]})."""
    texts = B.texts(df, drop)
    probs_out = []
    spec_out = {f: [] for f in specialists}
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s:s + batch_size], padding=True, truncation=True, max_length=B.MAXLEN,
                  return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits, _, expert_logits = model.head_outputs(**enc)
        probs_out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        for fam in specialists:
            idx = CLASSES.index(fam)
            ex = expert_logits[:, idx - 1, :].float()
            others = torch.cat((ex[:, :idx], ex[:, idx + 1:]), dim=1)
            log_odds = (ex[:, idx] - others.logsumexp(dim=1)).cpu().numpy()
            spec_out[fam].append(log_odds)
    probs = np.concatenate(probs_out, axis=0)
    specs = {f: np.concatenate(v, axis=0) for f, v in spec_out.items()}
    return probs, specs


def calibrate_union_thresholds(cal_probs, cal_specs, global_q=0.995, spec_q=0.9985, specialists=None):
    """Calibrate global + specialist thresholds strictly on held-out training benign."""
    specs_list = tuple(specialists) if specialists is not None else tuple(cal_specs.keys())
    ib = CLASSES.index("benign")
    g_score = 1.0 - cal_probs[:, ib]
    g_thr = float(np.quantile(g_score, global_q, method="higher"))
    s_thrs = {f: float(np.quantile(cal_specs[f], spec_q, method="higher")) for f in specs_list}
    cal_flag = g_score >= g_thr
    for f in specs_list:
        cal_flag |= cal_specs[f] >= s_thrs[f]
    return g_thr, s_thrs, float(cal_flag.mean())


def score_dataset(name, df, probs, specs, g_thr, s_thrs, specialists=None, return_arrays=False):
    specs_list = tuple(specialists) if specialists is not None else tuple(s_thrs.keys())
    ib = CLASSES.index("benign")
    g_score = 1.0 - probs[:, ib]
    g_flag = g_score >= g_thr

    att = probs.copy()
    att[:, ib] = -1.0
    pred_fam = np.asarray(CLASSES)[att.argmax(axis=1)]

    # If a specialist triggers on a flow missed by global gate, assign that specialist's family
    flag = g_flag.copy()
    best_margin = np.full(len(df), -1e9, dtype=np.float64)
    for f in specs_list:
        sf = specs[f] >= s_thrs[f]
        margin = specs[f] - s_thrs[f]
        override = (~g_flag) & sf & (margin > best_margin)
        pred_fam = np.where(override, f, pred_fam)
        best_margin = np.where(override, margin, best_margin)
        flag |= sf

    fam = df["family"].to_numpy()
    is_ben = fam == "benign"
    far = float(flag[is_ben].mean())
    per_fam = {}
    for f in sorted(set(fam) - {"benign"}):
        m = fam == f
        det = float(flag[m].mean())
        cls_rec = float((flag[m] & (pred_fam[m] == f)).mean())
        per_fam[f] = {"n": int(m.sum()), "recall": round(det, 4), "class_recall": round(cls_rec, 4)}
    mean_rec = float(np.mean([v["recall"] for v in per_fam.values()]))
    macro_f1 = M.macro_f1(fam, np.where(flag, pred_fam, "benign"), list(CLASSES))
    tp = int((flag & ~is_ben).sum())
    fp = int((flag & is_ben).sum())
    fn = int((~flag & ~is_ben).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    bin_f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    rep = {
        "set": name,
        "n": int(len(df)),
        "far": round(far, 4),
        "mean_recall": round(mean_rec, 4),
        "macro_f1": macro_f1,
        "binary_f1": {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(bin_f1, 4)},
        "recall": per_fam,
    }
    return (rep, flag, pred_fam) if return_arrays else rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--global-q", type=float, default=0.995)
    ap.add_argument("--spec-q", type=float, default=0.9985)
    args = ap.parse_args()

    import torch as _t
    if _t.cuda.is_available():
        gpu_guard()
    TCH.connect()
    neo4j_status = check_neo4j_context()
    policy = json.loads((args.ckpt_dir / "policy.json").read_text())
    train_caps = policy["train"]
    drop = tuple(policy.get("drop", []))
    seed = int(policy.get("seed", 42))
    encoder = policy["encoder"]

    provenance = {}
    def load_with_ctx(caps):
        df = pd.concat([TCH.load_capture(c, provenance) for c in caps], ignore_index=True)
        for c in df["capture"].unique():
            m = df["capture"] == c
            df.loc[m, V.CTX_COLS] = B.causal_context(df[m]).to_numpy()
        return df

    train_df = load_with_ctx(train_caps)
    _, cal = B.holdout_split(train_df, seed)
    cb = cal[cal["family"] == "benign"].reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.ckpt_dir)
    model = CM.EncoderChainMoE(encoder).to(device)
    model.load_state_dict(torch.load(args.ckpt_dir / "weights.pt", map_location=device))
    model.eval()

    cal_p, cal_s = infer_with_specialists(model, tok, cb, drop, device)
    g_thr, s_thrs, cal_far = calibrate_union_thresholds(cal_p, cal_s, args.global_q, args.spec_q)
    print(f"CAL_DONE cal_benign={len(cb)} cal_union_far={cal_far:.4f} g_thr={g_thr:.4f} s_thrs={s_thrs}", flush=True)

    results = []
    for tc in args.test:
        tdf = load_with_ctx([tc])
        tp, ts = infer_with_specialists(model, tok, tdf, drop, device)
        rep, flag, pred_fam = score_dataset(tc, tdf, tp, ts, g_thr, s_thrs, return_arrays=True)
        import numpy as _np
        dump = tdf[[c for c in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "FLOW_START", "edr_seen")
                    if c in tdf]].copy()
        dump.insert(0, "family", tdf["family"].to_numpy())
        dump["flag"], dump["pred_family"] = flag, pred_fam
        dump_path = f"{str(args.out).rsplit('.', 1)[0]}.{tc.split('/')[1]}_{tc.split('/')[2]}.scores.csv.gz"
        # %.6g would round epoch seconds to ~3 h and break per-incident windows
        if "FLOW_START" in dump:
            dump["FLOW_START"] = dump["FLOW_START"].map("{:.3f}".format)
        dump.to_csv(dump_path, index=False, float_format="%.6g")
        rep["scores_csv"] = dump_path
        def _union(frame):
            fp, fs = infer_with_specialists(model, tok, frame, drop, device)
            fl = (1.0 - fp[:, CLASSES.index("benign")]) >= g_thr
            for f in s_thrs:
                fl = fl | (fs[f] >= s_thrs[f])
            return fl
        rep["invariance"] = CM.invariance_subsampled(_union, tdf)
        results.append(rep)
        print(f"SCORES_DUMPED {dump_path} flips {{a: v['flip_rate'] for a, v in rep['invariance'].items()}}", flush=True)
        pf = {k: v["recall"] for k, v in rep["recall"].items()}
        print(f"RESULT | {tc} | FAR {rep['far']:.4f} | mean_recall {rep['mean_recall']} | macro_F1 {rep['macro_f1']} | bin_F1 {rep['binary_f1']['f1']} | {pf}", flush=True)

    out_obj = {
        "source": "clickhouse:idslab_ml.flows",
        "neo4j": neo4j_status,
        "checkpoint": str(args.ckpt_dir),
        "cal_benign": len(cb),
        "cal_union_far": round(cal_far, 5),
        "global_q": args.global_q,
        "spec_q": args.spec_q,
        "global_threshold": g_thr,
        "specialist_thresholds": s_thrs,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2))


if __name__ == "__main__":
    main()
