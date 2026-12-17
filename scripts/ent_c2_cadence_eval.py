"""
ent_c2_cadence_eval.py -- Train & benchmark the Modular V4 C2CadenceSpecialist plug-in
straight from ClickHouse idslab_ml.flows, then evaluate both standalone and combined
with Tier-1 + Hybrid V3+V4 on holdout entTLS1/span and entTLS1/erspan.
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
import ent_chainmoe_v4_modular as V4
import ent_compose_v4_cascade as C4
import ent_tier1_rl_cascade as RL
import train_from_clickhouse as TCH
from chainv2_moe.c2_cadence import C2CadenceSpecialist, build_cadence_features
from chainv2_moe.registry import SpecialistRegistry
from edr_experiment import gpu_guard


def real_c2_mask(df: pd.DataFrame) -> np.ndarray:
    """Identify true C2 beacon flows in entTLS1 (excluding collateral ICMP/mDNS/IGMP/benign web)."""
    is_c2 = df["family"].to_numpy() == "c2_tasking_beacon"
    src = df["IPV4_SRC_ADDR"].astype(str)
    dst = df["IPV4_DST_ADDR"].astype(str)
    dport = df["L4_DST_PORT"].astype(int)
    real = (
        ((dst == "203.0.113.50") & (dport == 8888))
        | (src.isin(["10.20.0.12", "10.20.0.23"]) & (dst == "203.0.113.80") & (dport == 8443))
        | ((src == "10.20.0.12") & (dst == "203.0.113.66") & (dport == 8000))
    ).to_numpy()
    return is_c2 & real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-ckpt", type=Path, required=True)
    ap.add_argument("--v4-plugins", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--extra-attack-caps", nargs="*", default=[])
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--window-s", type=float, default=900.0)
    ap.add_argument("--cal-q", type=float, default=0.9985)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    TCH.check_partitions(args.train, args.test)
    gpu_guard()
    TCH.connect()

    provenance = {}
    tr = V2.load_from_clickhouse(args.train, provenance, use_long=True)
    # Build causal pair cadence per capture BEFORE splitting
    cad_parts = []
    for c in tr["capture"].unique():
        m = tr["capture"] == c
        cad_parts.append(pd.DataFrame(build_cadence_features(tr[m], window_s=args.window_s), index=tr.index[m]))
    x_tr_all = pd.concat(cad_parts).loc[tr.index].to_numpy(dtype=np.float32)
    del cad_parts
    gc.collect()

    fit_idx, cal_idx = [], []
    fit_df, cal_df = B.holdout_split(tr, args.seed)
    fit_mask = tr.index.isin(fit_df.index)
    cal_mask = tr.index.isin(cal_df.index)

    # Extra attack captures (e.g. capR8, capR9) for even richer C2 cadence diversity
    x_extra_list, y_extra_list = [], []
    if args.extra_attack_caps:
        ex_df = V2.load_extra_attack_captures(args.extra_attack_caps, use_long=True)
        for c in ex_df["capture"].unique():
            m = ex_df["capture"] == c
            xc = build_cadence_features(ex_df[m], window_s=args.window_s)
            yc = (ex_df.loc[m, "family"].to_numpy() == "c2_tasking_beacon").astype(np.int32)
            x_extra_list.append(xc)
            y_extra_list.append(yc)
        del ex_df
        gc.collect()

    # Train C2CadenceSpecialist strictly on fit (pos = c2_tasking_beacon, neg = benign + non-C2)
    rng = np.random.default_rng(args.seed)
    fams_fit = tr.loc[fit_mask, "family"].to_numpy()
    x_fit_base = x_tr_all[fit_mask]
    pos_i = np.where(fams_fit == "c2_tasking_beacon")[0]
    neg_i = np.where(fams_fit != "c2_tasking_beacon")[0]
    if len(neg_i) > 250000:
        neg_i = rng.choice(neg_i, 250000, replace=False)

    x_fit = np.vstack([x_fit_base[pos_i], x_fit_base[neg_i]] + x_extra_list)
    y_fit = np.concatenate([np.ones(len(pos_i), dtype=np.int32), np.zeros(len(neg_i), dtype=np.int32)] + y_extra_list)

    # Calibrate strictly on healthy-EDR cal_benign
    cb_mask = cal_mask & (tr["family"].to_numpy() == "benign")
    if "edr_seen" in tr.columns:
        cap_edr = tr.loc[cb_mask].groupby("capture")["edr_seen"].mean()
        healthy = set(cap_edr[cap_edr >= 0.05].index.tolist())
        if healthy:
            cb_mask &= tr["capture"].isin(healthy).to_numpy()
    x_cal_ben = x_tr_all[cb_mask]

    c2_spec = C2CadenceSpecialist(window_s=args.window_s, seed=args.seed)
    meta = c2_spec.fit(x_fit, y_fit, x_cal_ben, cal_q=args.cal_q)
    c2_spec.save(args.v4_plugins, name="c2_cadence")
    print("C2_CADENCE_SAVED", meta, flush=True)

    # Fit Tier-1 LightGBM on same fit_df / cal_benign
    fit_ben = fit_df[fit_df["family"] == "benign"]
    if len(fit_ben) > 150000:
        fit_ben = fit_ben.iloc[rng.choice(len(fit_ben), 150000, replace=False)]
    t1 = RL.Tier1PreFilter(target_pass_rate=0.12, seed=args.seed).fit(
        pd.concat([fit_ben, fit_df[fit_df["family"] != "benign"]], ignore_index=True),
        tr.loc[cb_mask].reset_index(drop=True),
    )
    del tr, fit_df, cal_df, x_tr_all, x_fit, y_fit, x_cal_ben
    gc.collect()

    # Load frozen v3 + V4 plugins
    policy = json.loads((args.v3_ckpt / "policy.json").read_text())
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

    results = []
    for tc in args.test:
        tdf = V2.load_from_clickhouse([tc], provenance, use_long=True)
        x_t = build_cadence_features(tdf, window_s=args.window_s)
        fl_cad, sc_cad = c2_spec.predict(x_t)

        t1_mask, _ = t1.route_mask(tdf)
        emb_t, probs_t, exp_t = C4.extract_full_v3_outputs(model, tok, tdf, drop, device)
        v4_t = reg.score_all(emb_t)
        fl_h, pf_h = C4.compose_predict(probs_t, exp_t, v4_t, g_thr, v3_exp_thr, reg.thresholds)

        # Union: (Tier-1 & Hybrid V3+V4) OR C2CadenceSpecialist
        fl_union = (fl_h & t1_mask) | fl_cad
        pf_union = np.where((~(fl_h & t1_mask)) & fl_cad, "c2_tasking_beacon", np.where(fl_h & t1_mask, pf_h, "benign"))

        rep = V4.summarize_predictions(f"{tc}|tier1_hybrid_v4_plus_c2cadence", tdf, fl_union, pf_union)
        rm = real_c2_mask(tdf)
        ben_m = tdf["family"].to_numpy() == "benign"
        rep["c2_cadence_standalone_far"] = round(float(fl_cad[ben_m].mean()), 4)
        rep["c2_cadence_standalone_real_c2_recall"] = round(float(fl_cad[rm].mean()), 4) if rm.any() else None
        rep["union_real_c2_recall"] = round(float(fl_union[rm].mean()), 4) if rm.any() else None
        rep["real_c2_n"] = int(rm.sum())
        rep["real_c2_sessions"] = {}
        for (sc, s, d, p), g in tdf[rm].groupby(["Scenario", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT"]):
            idx_g = g.index
            rep["real_c2_sessions"][f"{sc}|{s}->{d}:{p}"] = {
                "n": int(len(g)),
                "recall": round(float(fl_union[idx_g].mean()), 4),
            }
        results.append(rep)
        print(
            f"V4_C2CAD | {tc} | FAR={rep['far']:.4f} | mean_recall={rep['mean_recall']:.4f} | "
            f"REAL_C2_RECALL={rep['union_real_c2_recall']:.4f} (n={rep['real_c2_n']}) | "
            f"cad_only_real_c2={rep['c2_cadence_standalone_real_c2_recall']} cad_far={rep['c2_cadence_standalone_far']} | "
            f"{ {k: v['recall'] for k, v in rep['recall'].items()} }",
            flush=True,
        )
        del tdf, x_t, emb_t, probs_t, exp_t, v4_t
        gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"c2_cadence_meta": meta, "results": results}, indent=2, default=str))
    print("C2_CADENCE_EVAL_DONE", args.out, flush=True)


if __name__ == "__main__":
    main()
