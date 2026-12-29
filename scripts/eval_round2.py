"""
eval_round2.py -- round-2 lab evaluation on capture B (independent test set).

  MAHA   Unsupervised: frozen GNN-gate encoder embeddings (60 s graph windows),
         Mahalanobis distance to the BENIGN baseline (cap_base_dns, first 2/3 by
         time); alert threshold = q0.999 of the held-out last 1/3. No attack data.
  LGBM   Supervised local adaptation: LightGBM trained on capture A's labelled
         flows (benign + each ATT&CK test), applied to capture B. The 33 raw
         NetFlow columns among the GNN model's 41 inputs (raw values -- trees need
         no scaling and can learn the 8 derived ratios themselves).
         Two heads: binary (attack vs benign) and per-technique.

Per technique: flow-level detection rate (and, for LGBM, share typed as the
right technique); benign false-alarm rate. Labels (Scenario column) are used
only for LGBM training on A and for scoring on B.

Usage: python3 eval_round2.py cap_base_dns capA capB out_prefix
"""

import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import lab_detect as L
import model_unsup as MU

R = L.R
FEATURES = [R.ALL_FEATURE_NAMES[i] for i in R.KEEP_IDX if R.ALL_FEATURE_NAMES[i] in R.NETFLOW_V2_FEATURES]


def maha(base_dir, test_dir, device):
    g_mean, g_std = L.parse_scaler()
    xb, sb, db, nb, mb = MU.load_flows(f"{base_dir}/lab_flows.csv", g_mean, g_std)
    xt, st, dt, nt, mt = MU.load_flows(f"{test_dir}/lab_flows.csv", g_mean, g_std)
    ae = MU.AE(L.load_model(device), xb.shape[1]).to(device)
    eb, et = MU.embeddings(ae, xb, sb, db, nb, device), MU.embeddings(ae, xt, st, dt, nt, device)
    fit = (mb["FLOW_START"] < mb["FLOW_START"].quantile(2 / 3)).values
    mu = eb[fit].mean(0)
    prec = np.linalg.inv(np.cov(eb[fit], rowvar=False) + 1e-3 * np.eye(eb.shape[1]))
    score = lambda e: np.einsum("ij,jk,ik->i", e - mu, prec, e - mu)
    thr = float(np.quantile(score(eb[~fit]), 0.999))
    return score(et) > thr, mt["Scenario"].values, thr


def lgbm(train_dir, test_dir):
    tr = pd.concat([pd.read_csv(f"{d}/lab_flows.csv") for d in train_dir.split(",")], ignore_index=True)  # e.g. "capA,capA2"
    te = pd.read_csv(f"{test_dir}/lab_flows.csv")
    classes = sorted(set(tr["Scenario"]))
    cidx = {c: i for i, c in enumerate(classes)}
    ytr = tr["Scenario"].map(cidx).values
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, class_weight="balanced",
                  random_state=42, n_jobs=8, verbose=-1)
    multi = lgb.LGBMClassifier(**params).fit(tr[FEATURES], ytr)
    binary = lgb.LGBMClassifier(**params).fit(tr[FEATURES], (tr["Scenario"] != "benign").astype(int))
    pred_tech = np.array(classes)[multi.predict(te[FEATURES])]
    pred_bin = binary.predict(te[FEATURES]).astype(bool)
    imp = sorted(zip(binary.booster_.feature_importance("gain"), FEATURES), reverse=True)[:8]
    return pred_bin, pred_tech, te["Scenario"].values, classes, imp


def main(base_dir, a_dir, b_dir, out_prefix):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m_alert, scen_b, m_thr = maha(base_dir, b_dir, device)
    l_bin, l_tech, scen_b2, classes, imp = lgbm(a_dir, b_dir)
    assert (scen_b == scen_b2).all()
    techs = [c for c in pd.unique(scen_b) if c != "benign"]
    ben = scen_b == "benign"
    print(f"\ncapture B: {len(scen_b):,} flows | benign {ben.sum():,} | Mahalanobis threshold {m_thr:.1f}")
    print(f"{'technique':<24} {'flows':>7} | {'MAHA det':>8} | {'LGBM det':>8} {'LGBM right type':>15}")
    rep = {}
    for t in techs:
        m = scen_b == t
        rep[t] = {"flows": int(m.sum()), "maha_dr": float(m_alert[m].mean() * 100),
                  "lgbm_dr": float(l_bin[m].mean() * 100), "lgbm_type": float((l_tech[m] == t).mean() * 100)}
        print(f"{t:<24} {m.sum():>7,} | {rep[t]['maha_dr']:>7.1f}% | {rep[t]['lgbm_dr']:>7.1f}% {rep[t]['lgbm_type']:>14.1f}%")
    far = {"maha": float(m_alert[ben].mean() * 100), "lgbm_bin": float(l_bin[ben].mean() * 100),
           "lgbm_multi": float((l_tech[ben] != "benign").mean() * 100)}
    present = sorted(set(scen_b))
    mf1 = f1_score(scen_b, l_tech, labels=present, average="macro", zero_division=0) * 100
    print(f"{'benign false alarms':<24} {ben.sum():>7,} | {far['maha']:>7.2f}% | {far['lgbm_bin']:>7.2f}% "
          f"(per-technique head: {far['lgbm_multi']:.2f}%)")
    print(f"LightGBM per-technique macro F1 on capture B: {mf1:.2f}%")
    print("LightGBM (binary) top features by gain: " + ", ".join(f"{f}" for _, f in imp))
    json.dump({"per_technique": rep, "benign_far": far, "lgbm_macro_f1": mf1, "maha_threshold": m_thr},
              open(f"{out_prefix}_report.json", "w"), indent=2)
    print(f"saved {out_prefix}_report.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
