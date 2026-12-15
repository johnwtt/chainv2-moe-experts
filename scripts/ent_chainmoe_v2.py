"""
ent_chainmoe_v2.py -- ClickHouse-fed ChainMoE trainer & evaluator fixing all 4 bottlenecks:
  1. Direct ClickHouse input (idslab_ml.flows + idslab_ml.captures) with SHA-256 provenance
     and Neo4j health check.
  2. Long-horizon cadence context enabled (B.LONG = True, B.MAXLEN = 384: f60, f600, svc600,
     svc3600, hosts600, gapcv) for slow C2 beacons, exfiltration, and lateral movement.
  3. Full shortcut mitigation enabled together: --mitigate (drop TCP_WIN + TTL/src_port
     nuisance_augment), --load-aug 16 (LogUniform load scaling to pass load invariance),
     and --edr-dropout 0.25 (robustness across varying edr_seen rates).
  4. Calibrated 3-specialist union gating using ChainMoE's built-in one-vs-rest specialist
     heads (c2_tasking_beacon, exfiltration, lateral_movement) strictly on held-out
     training benign (cal_benign) so union FAR stays < 1% with zero test-set tuning.

Usage (on 10.0.12.30):
  python3 ent_chainmoe_v2.py ent/results/entTLS1_chainMoE_v2_modernbert.json \
      --train ent/benignHeavy1/span ent/benignHeavy1/erspan ent/entA/span ... \
      --test ent/entTLS1/span ent/entTLS1/erspan \
      --encoder answerdotai/ModernBERT-base --benign-n 200000 --attack-per-batch 16 \
      --mitigate --load-aug 16 --load-share 0.5 --edr-dropout 0.25 --long
"""

import argparse
import gc
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import bert_v2_eval as V
import chainv2_moe.model as CM_MOD
import ent_bert as B
import ent_chainmoe as CM
import ent_ch_chainmoe_eval as EV
import ent_moe_true as M
import mldb
import shortcut_guard as G
import train_from_clickhouse as TCH
from chainv2_moe.model import CLASSES, EXPERTS, SPECIALISTS
from edr_experiment import gpu_guard


def load_from_clickhouse(caps, provenance, use_long=True):
    """Load captures directly from ClickHouse idslab_ml.flows and add causal (+ long) context."""
    parts = [TCH.load_capture(c, provenance) for c in caps]
    df = pd.concat(parts, ignore_index=True)
    for c in df["capture"].unique():
        m = df["capture"] == c
        df.loc[m, V.CTX_COLS] = B.causal_context(df[m]).to_numpy()
        if use_long:
            df.loc[m, B.CTX_LONG_COLS] = B.add_context_long(df[m])[B.CTX_LONG_COLS].to_numpy()
    return df


def load_extra_attack_captures(caps, use_long=True):
    """Load attack-only rows (in CLASSES) from extra ClickHouse captures with full causal context."""
    parts = []
    valid = set(CLASSES) - {"benign"}
    fields = ["row_id", *mldb.NETFLOW, "FLOW_START", "Label", "Attack", "Scenario",
              "family", *mldb.EDR, *mldb.LAT]
    for c in caps:
        query = (f"SELECT {', '.join(fields)} FROM {mldb.DB}.flows "
                 f"WHERE capture = '{c}' ORDER BY row_id")
        df = mldb.df(query)
        if df.empty:
            continue
        df = df.drop(columns=["row_id"], errors="ignore")
        df["capture"] = c
        df["run"] = c.split("/")[-1]
        df.loc[:, V.CTX_COLS] = B.causal_context(df).to_numpy()
        if use_long:
            df.loc[:, B.CTX_LONG_COLS] = B.add_context_long(df)[B.CTX_LONG_COLS].to_numpy()
        att = df[df["family"].isin(valid)].copy()
        if len(att):
            parts.append(att)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--encoder", default="answerdotai/ModernBERT-base")
    ap.add_argument("--benign-n", type=int, default=200000)
    ap.add_argument("--attack-cap", type=int, default=4000)
    ap.add_argument("--attack-per-batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--global-q", type=float, default=0.995)
    ap.add_argument("--spec-q", type=float, default=0.9985)
    ap.add_argument("--mitigate", action="store_true")
    ap.add_argument("--load-aug", type=float, default=16.0)
    ap.add_argument("--load-share", type=float, default=0.5)
    ap.add_argument("--edr-dropout", type=float, default=0.25)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--specialists", nargs="+", default=list(SPECIALISTS),
                    help="Attack families supervised & calibrated with specialist one-vs-rest heads")
    ap.add_argument("--extra-attack-caps", nargs="*", default=[],
                    help="Extra ClickHouse captures contributing attack-only rows (in CLASSES) to fit")
    ap.add_argument("--clean-cal", action="store_true",
                    help="Exclude dead-EDR captures (avg edr_seen < 0.05) from cal_benign")
    args = ap.parse_args()

    specialists = tuple(args.specialists)
    for f in specialists:
        if f not in EXPERTS:
            raise ValueError(f"Unknown specialist family: {f}")
    CM_MOD.SPECIALISTS = specialists

    TCH.check_partitions(args.train, args.test)
    gpu_guard()
    TCH.connect()
    neo4j_status = EV.check_neo4j_context()

    if args.long:
        B.LONG = True
        B.MAXLEN = 384
    V.EPOCHS = int(args.epochs)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    drop = B.TCP_WIN if args.mitigate else ()

    provenance = {}
    tr = load_from_clickhouse(args.train, provenance, use_long=args.long)

    fit, cal = B.holdout_split(tr, args.seed)
    del tr
    gc.collect()
    if args.extra_attack_caps:
        extra_att = load_extra_attack_captures(args.extra_attack_caps, use_long=args.long)
        if len(extra_att):
            print("EXTRA_ATTACK_COUNTS", extra_att["family"].value_counts().to_dict(), flush=True)
            fit = pd.concat([fit, extra_att], ignore_index=True)
            del extra_att
            gc.collect()
    fit = CM.sample_large(fit, args.benign_n, args.attack_cap, rng)
    cb = cal[cal["family"] == "benign"].reset_index(drop=True)
    if args.clean_cal and "edr_seen" in cb.columns and "capture" in cb.columns:
        cap_edr = cb.groupby("capture")["edr_seen"].mean()
        healthy = cap_edr[cap_edr >= 0.05].index.tolist()
        if healthy:
            dropped = sorted(set(cb["capture"].unique()) - set(healthy))
            cb = cb[cb["capture"].isin(healthy)].reset_index(drop=True)
            print(f"CLEAN_CAL kept={len(cb)} dropped_dead_edr_caps={dropped}", flush=True)
    del cal
    gc.collect()
    if args.mitigate:
        fit = G.nuisance_augment(fit, share=0.5, attrs=("ttl", "src_port"), seed=args.seed)
    if args.load_aug > 1.0:
        fit = CM.load_scale(fit, args.load_share, args.load_aug, args.seed + 1)
    if args.edr_dropout > 0:
        fit = B.edr_dropout(fit, args.edr_dropout, args.seed + 2)

    print("FIT_COUNTS", fit["family"].value_counts().to_dict(), flush=True)
    print("SPECIALISTS", specialists, flush=True)
    classes = list(CLASSES)
    model, tok = CM.train(
        fit, classes, drop, args.seed, device,
        encoder=args.encoder, attack_per_batch=args.attack_per_batch,
    )
    del fit
    gc.collect()

    cal_benign_n = len(cb)
    cal_p, cal_s = EV.infer_with_specialists(model, tok, cb, drop, device, specialists=specialists)
    g_thr, s_thrs, cal_far = EV.calibrate_union_thresholds(cal_p, cal_s, args.global_q, args.spec_q, specialists=specialists)
    del cb, cal_p, cal_s
    gc.collect()

    ckpt = args.out.with_suffix(".checkpoint")
    ckpt.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt / "weights.pt")
    tok.save_pretrained(ckpt)
    policy = {
        "encoder": args.encoder,
        "classes": classes,
        "specialists": list(specialists),
        "extra_attack_caps": list(args.extra_attack_caps),
        "clean_cal": args.clean_cal,
        "long": args.long,
        "maxlen": B.MAXLEN,
        "drop": list(drop),
        "mitigate": args.mitigate,
        "load_aug": args.load_aug,
        "edr_dropout": args.edr_dropout,
        "seed": args.seed,
        "global_q": args.global_q,
        "spec_q": args.spec_q,
        "global_threshold": g_thr,
        "specialist_thresholds": s_thrs,
        "cal_benign": cal_benign_n,
        "cal_union_far": cal_far,
        "train": args.train,
    }
    (ckpt / "policy.json").write_text(json.dumps(policy, indent=2))
    print(f"CHECKPOINT_SAVED {ckpt} cal_union_far={cal_far:.4f} g_thr={g_thr:.4f} s_thrs={s_thrs}", flush=True)

    results = []
    for tc in args.test:
        tdf = load_from_clickhouse([tc], provenance, use_long=args.long)
        tp, ts = EV.infer_with_specialists(model, tok, tdf, drop, device, specialists=specialists)
        rep = EV.score_dataset(tc, tdf, tp, ts, g_thr, s_thrs, specialists=specialists)

        def union_score_fn(frame):
            fp, fs = EV.infer_with_specialists(model, tok, frame, drop, device, specialists=specialists)
            fl = (1.0 - fp[:, classes.index("benign")]) >= g_thr
            for f in specialists:
                fl |= fs[f] >= s_thrs[f]
            return fl

        rep["invariance"] = CM.invariance_subsampled(union_score_fn, tdf)
        results.append(rep)
        pf = {k: v["recall"] for k, v in rep["recall"].items()}
        inv = {k: v["flip_rate"] for k, v in rep["invariance"].items()}
        print(
            f"V2_RESULT | {tc} | FAR {rep['far']:.4f} | mean_recall {rep['mean_recall']} | "
            f"macro_F1 {rep['macro_f1']} | bin_F1 {rep['binary_f1']['f1']} | flips {inv} | {pf}",
            flush=True,
        )
        del tdf, tp, ts
        gc.collect()

    out_obj = {
        "source": "clickhouse:idslab_ml.flows",
        "neo4j": neo4j_status,
        "policy": policy,
        "inputs": provenance,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_obj, indent=2, default=str))


if __name__ == "__main__":
    main()
