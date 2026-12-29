"""
lab_detect.py -- run the GNN-gate + CNN IDS on flows captured in the enclosed lab.

Loads the trained checkpoint and the shared scaler (parsed from the training
log), passes the lab flows through the exact training-time feature pipeline
(run_local_4seen_gnngate.load_clean_csv: 10 artifact columns dropped, derived
features, shared z-score), builds the IP graph from all lab flows, and runs
Stage 1 (gate on [features || GNN embedding]) and, for gated flows, Stage 2
(CNN + GNN fusion -> attack type). Labels from the scenario log are used only
to score.

Usage: python3 lab_detect.py lab_flows.csv out_prefix
"""

import json
import os
import re
import sys
import textwrap

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RESEARCH = "/home/darkweb/graphids_research"
sys.path.insert(0, RESEARCH)
import run_local_4seen_gnngate as R  # noqa: E402  (module-level helpers only)

sys.path.insert(0, R.REPO_DIR)
from models.graphids import SAGELayer  # noqa: E402
from train_full_dataset_ensemble import HypersphericalPrototypeClassifier  # noqa: E402

CKPT = f"{R.OUTPUT_DIR}/hierarchical_graphids_multidomain_4seen_gnngate.ckpt"
LOG = f"{R.OUTPUT_DIR}/train_4seen_gnngate.log"


def parse_scaler():
    names = [R.ALL_FEATURE_NAMES[i] for i in R.KEEP_IDX]
    stats = {}
    for line in open(LOG):
        m = re.match(r"\s+(\S+)\s+mean\s+(\S+)\s+std\s+(\S+)\s*$", line)
        if m and m.group(1) in names:
            stats[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    assert len(stats) == len(names), f"parsed {len(stats)}/{len(names)} scaler entries"
    return (np.array([stats[n][0] for n in names], dtype=np.float32),
            np.array([stats[n][1] for n in names], dtype=np.float32))


def load_model(device):
    src = open(os.path.join(RESEARCH, "run_local_4seen_gnngate.py")).read()
    a = src.index("    class FlowCNNGroupNorm(nn.Module):")
    b = src.index("    device = torch.device(", a)
    ns = {"nn": nn, "torch": torch, "F": F, "SAGELayer": SAGELayer,
          "HypersphericalPrototypeClassifier": HypersphericalPrototypeClassifier}
    exec(textwrap.dedent(src[a:b]), ns)
    m = ns["HierarchicalPrototypeHybridCNNGNN"](edim_in=R.NUM_INPUT_FEATURES, ndim_in=128, edim_out=128,
                                               num_attack_classes=R.NUM_ATTACK_CLASSES, temperature=12.0,
                                               dropout=0.10).to(device)
    m.load_state_dict(torch.load(CKPT, map_location=device))
    return m.eval()


@torch.no_grad()
def detect(model, device, x, src, dst, n_nodes):
    ei = torch.from_numpy(np.stack([src, dst])).to(device)
    ea = torch.from_numpy(x).to(device)

    # Two-Level Host-Macro Median Aggregation
    pair_id = ei[0].to(torch.int64) * n_nodes + ei[1].to(torch.int64)
    uniq_pairs, inv_edges = torch.unique(pair_id, return_inverse=True)
    U = len(uniq_pairs)
    pair_dst = (uniq_pairs % n_nodes).to(torch.int64)

    pair_sum = torch.zeros(U, ea.shape[1], device=device, dtype=ea.dtype)
    pair_cnt = torch.zeros(U, 1, device=device, dtype=ea.dtype)
    pair_sum.scatter_add_(0, inv_edges.unsqueeze(1).expand(-1, ea.shape[1]), ea)
    pair_cnt.scatter_add_(0, inv_edges.unsqueeze(1), torch.ones_like(inv_edges.unsqueeze(1), dtype=ea.dtype))
    pair_means = pair_sum / pair_cnt.clamp(min=1.0)

    node_agg = torch.zeros(n_nodes, ea.shape[1], device=device, dtype=ea.dtype)
    uniq_dsts = torch.unique(pair_dst)
    for d in uniq_dsts:
        hosts_for_d = pair_means[pair_dst == d]
        if hosts_for_d.shape[0] <= 2:
            node_agg[d] = hosts_for_d.mean(dim=0)
        else:
            node_agg[d] = torch.median(hosts_for_d, dim=0).values

    node = model.gnn_encoder.relu(model.gnn_encoder.fc_neigh(node_agg))
    p, cls = [], []
    for s in range(0, ei.shape[1], 65536):
        e = min(s + 65536, ei.shape[1])
        zg = model.gnn_encoder.fc_edge(torch.cat([node[ei[0, s:e]], node[ei[1, s:e]]], dim=1))
        p.append(torch.sigmoid(model.gate_logits(ea[s:e], zg)).cpu())
        zc = model.cnn_encoder(ea[s:e])
        g = torch.sigmoid(model.gate_fc(torch.cat([zc, zg], dim=-1)))
        cls.append((model.attack_classifier(g * zc + (1 - g) * zg).argmax(dim=1) + 1).cpu())
    return torch.cat(p).numpy(), torch.cat(cls).numpy()


def main(flows_csv, out_prefix):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_mean, g_std = parse_scaler()
    model = load_model(device)
    x, src, dst, codes, classes, n_nodes, n = R.load_clean_csv(flows_csv, normalize=False)
    R.standardize_inplace(x, g_mean, g_std)
    p, cls = detect(model, device, x, src, dst, n_nodes)
    alert = p >= 0.5
    pred = np.where(alert, cls, 0)

    meta = pd.read_csv(flows_csv, usecols=["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "Scenario", "Attack"])
    meta["truth_type"] = [R.normalize_attack_to_type(a) for a in meta["Attack"]]
    meta["p_attack"], meta["alert"] = p, alert
    meta["pred_type"] = [R.ALL_CLASSES[c] for c in pred]
    meta.to_csv(f"{out_prefix}_predictions.csv", index=False)

    is_att = meta["truth_type"] != "Benign"
    print(f"\n{n:,} lab flows | attack flows {is_att.sum():,} | benign flows {(~is_att).sum():,}")
    print(f"Flow-level: detection rate {alert[is_att].mean() * 100:.2f}% | "
          f"false alarm rate {alert[~is_att].mean() * 100:.2f}% ({int(alert[~is_att].sum()):,} benign flows flagged)")
    report = {"flows": int(n), "detection_rate": float(alert[is_att].mean() * 100),
              "false_alarm_rate": float(alert[~is_att].mean() * 100), "scenarios": {}}
    print(f"\n{'scenario':<14} {'truth':<12} {'flows':>8} {'detected':>9} {'right type':>10}  predicted types (detected flows)")
    for scen, grp in meta.groupby("Scenario", sort=False):
        det = grp["alert"].mean() * 100
        right = (grp["pred_type"] == grp["truth_type"]).mean() * 100
        top = grp.loc[grp["alert"], "pred_type"].value_counts(normalize=True).head(3)
        top_s = ", ".join(f"{k} {v * 100:.0f}%" for k, v in top.items()) or "-"
        truth = grp["truth_type"].iloc[0]
        print(f"{scen:<14} {truth:<12} {len(grp):>8,} {det:>8.1f}% {right:>9.1f}%  {top_s}")
        report["scenarios"][scen] = {"truth": truth, "flows": int(len(grp)), "detected_pct": float(det),
                                     "right_type_pct": float(right), "top_predicted": top.round(4).to_dict()}

    # Host view: what an operator sees -- alerts per source IP.
    print("\nAlerts per host (as source of the flow):")
    for ip, grp in meta.groupby("IPV4_SRC_ADDR"):
        if grp["alert"].any() or ip.startswith("172.30.0.10") or ip == "172.30.0.20":
            top = grp.loc[grp["alert"], "pred_type"].value_counts().head(2)
            print(f"  {ip:<15} flows {len(grp):>7,} | alerts {int(grp['alert'].sum()):>7,} "
                  f"({grp['alert'].mean() * 100:5.1f}%) | " + ", ".join(f"{k} {v:,}" for k, v in top.items()))
    json.dump(report, open(f"{out_prefix}_report.json", "w"), indent=2)
    print(f"\nsaved {out_prefix}_predictions.csv and {out_prefix}_report.json")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
