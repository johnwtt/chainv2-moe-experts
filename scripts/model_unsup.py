"""
model_unsup.py -- unsupervised, locally-adapted detection built on our GNN-gate + CNN model.
(Graph context per IP is built from 60 s windows of traffic, see load_flows.)

No attack labels are used to fit anything. Two detectors, both from the
trained checkpoint (run_local_4seen_gnngate):

  AE   Self-supervised fine-tune: the model's encoder (GNN node means over the
       local IP graph -> SAGE edge embedding, CNN on the flow, gated fusion) is
       initialised from the checkpoint and trained with a new decoder to
       reconstruct the 41 standardized flow features of the BENIGN baseline,
       with MASK_FRAC of each flow's features hidden from the CNN (denoising).
       Anomaly score = reconstruction MSE.
  EMB  Frozen checkpoint encoder; Isolation Forest fit on its fused embeddings
       of baseline flows. Anomaly score = IF score.

Calibration: fit on the earliest FIT_FRAC of the baseline (by time); the alert
threshold is the THRESH_Q quantile of scores on the held-out rest. Host-level
alerts average flow scores per (source IP, WINDOW s) with their own threshold
from the held-out baseline windows. The test capture's Scenario labels are
used only for scoring.

Usage: python3 model_unsup.py baseline_flows.csv test_flows.csv scenarios.csv out_prefix
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab_detect as L  # noqa: E402  (checkpoint/scaler loading, module R)

R = L.R
FIT_FRAC, THRESH_Q, WINDOW = 2 / 3, 0.999, 10.0
MASK_FRAC, EPOCHS, BATCH, LR, SEED = 0.3, 40, 2048, 1e-3, 42


GRAPH_WINDOW = 60.0  # seconds of traffic that define each IP's graph context (streaming-style)


def load_flows(path, g_mean, g_std):
    """Graph context is time-local: an IP in a different GRAPH_WINDOW is a different node, so a
    node's mean over its incoming flows only covers recent traffic -- as a live deployment would."""
    x, src, dst, codes, classes, n_nodes, n = R.load_clean_csv(path, normalize=False)
    R.standardize_inplace(x, g_mean, g_std)
    meta = pd.read_csv(path, usecols=["IPV4_SRC_ADDR", "FLOW_START", "Scenario"])
    win = np.floor(meta["FLOW_START"].values / GRAPH_WINDOW).astype(np.int64)
    codes_all, uniq = pd.factorize(pd.MultiIndex.from_arrays([np.concatenate([src, dst]), np.concatenate([win, win])]))
    src_w, dst_w = codes_all[:n].astype(np.int64), codes_all[n:].astype(np.int64)
    return x, src_w, dst_w, len(uniq), meta


class AE(nn.Module):
    def __init__(self, base, n_feat):
        super().__init__()
        self.base = base
        self.dec = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, n_feat))

    def nodes(self, ei, x, n_nodes):
        g = self.base.gnn_encoder
        src, dst = ei[0], ei[1]
        pair_id = src.to(torch.int64) * n_nodes + dst.to(torch.int64)
        uniq_pairs, inv_edges = torch.unique(pair_id, return_inverse=True)
        U = len(uniq_pairs)
        pair_dst = (uniq_pairs % n_nodes).to(torch.int64)

        pair_sum = torch.zeros(U, x.shape[1], device=x.device, dtype=x.dtype)
        pair_cnt = torch.zeros(U, 1, device=x.device, dtype=x.dtype)
        pair_sum.scatter_add_(0, inv_edges.unsqueeze(1).expand(-1, x.shape[1]), x)
        pair_cnt.scatter_add_(0, inv_edges.unsqueeze(1), torch.ones_like(inv_edges.unsqueeze(1), dtype=x.dtype))
        pair_means = pair_sum / pair_cnt.clamp(min=1.0)

        node_agg = torch.zeros(n_nodes, x.shape[1], device=x.device, dtype=x.dtype)
        uniq_dsts = torch.unique(pair_dst)
        for d in uniq_dsts:
            hosts_for_d = pair_means[pair_dst == d]
            if hosts_for_d.shape[0] <= 2:
                node_agg[d] = hosts_for_d.mean(dim=0)
            else:
                node_agg[d] = torch.median(hosts_for_d, dim=0).values

        return g.relu(g.fc_neigh(node_agg))

    def embed(self, node, ei_b, x_cnn):
        zg = self.base.gnn_encoder.fc_edge(torch.cat([node[ei_b[0]], node[ei_b[1]]], dim=1))
        zc = self.base.cnn_encoder(x_cnn)
        g = torch.sigmoid(self.base.gate_fc(torch.cat([zc, zg], dim=-1)))
        return g * zc + (1 - g) * zg

    def forward(self, node, ei_b, x_cnn):
        return self.dec(self.embed(node, ei_b, x_cnn))


@torch.no_grad()
def scores_ae(ae, x, src, dst, n_nodes, device):
    ae.eval()
    ei = torch.from_numpy(np.stack([src, dst])).to(device)
    xt = torch.from_numpy(x).to(device)
    node = ae.nodes(ei, xt, n_nodes)
    out = []
    for s in range(0, len(x), 65536):
        rec = ae(node, ei[:, s:s + 65536], xt[s:s + 65536])
        out.append(((rec - xt[s:s + 65536]) ** 2).mean(1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embeddings(ae, x, src, dst, n_nodes, device):
    ae.eval()
    ei = torch.from_numpy(np.stack([src, dst])).to(device)
    xt = torch.from_numpy(x).to(device)
    node = ae.nodes(ei, xt, n_nodes)
    return torch.cat([ae.embed(node, ei[:, s:s + 65536], xt[s:s + 65536]).cpu()
                      for s in range(0, len(x), 65536)]).numpy()


def window_scores(meta, flow_scores):
    w = pd.DataFrame({"src": meta["IPV4_SRC_ADDR"].values,
                      "win": np.floor(meta["FLOW_START"].values / WINDOW).astype(np.int64),
                      "scenario": meta["Scenario"].values, "s": flow_scores})
    agg = w.groupby(["src", "win"], sort=False).agg(
        score=("s", "mean"), n=("s", "size"),
        scenario=("scenario", lambda s: s[s != "benign"].mode().iloc[0] if (s != "benign").any() else "benign"))
    return agg.reset_index()


def evaluate(name, base_scores, base_meta, cal_mask, test_scores, test_meta, scen):
    """Thresholds from held-out baseline only; labels used only for the printed scores."""
    f_thr = float(np.quantile(base_scores[cal_mask], THRESH_Q))
    bw = window_scores(base_meta, base_scores)
    bw_cal = bw[bw["win"] * WINDOW >= base_meta["FLOW_START"].quantile(FIT_FRAC)]
    w_thr = float(np.quantile(bw_cal["score"], THRESH_Q))
    tw = window_scores(test_meta, test_scores)
    tw["alert"] = tw["score"] > w_thr
    flow_alert = test_scores > f_thr
    print(f"\n=== {name} | flow threshold {f_thr:.4g}, host-window threshold {w_thr:.4g} (q{THRESH_Q} of held-out baseline)")
    print(f"{'scenario':<14} {'flow DR':>8} {'windows':>8} {'flagged':>8} {'detected?':>9} {'first alert':>11}")
    t0 = dict(zip(scen["name"], scen["start"]))
    res = {}
    for s in scen["name"]:
        fm = (test_meta["Scenario"] == s).values
        ww = tw[tw["scenario"] == s]
        hit = ww[ww["alert"]]
        first = max(hit["win"].min() * WINDOW + WINDOW - t0[s], 0) if len(hit) else None
        res[s] = {"flow_dr": float(flow_alert[fm].mean() * 100), "windows": int(len(ww)),
                  "windows_flagged_pct": float(ww["alert"].mean() * 100) if len(ww) else 0.0,
                  "detected": bool(len(hit)), "first_alert_s": first}
        print(f"{s:<14} {res[s]['flow_dr']:>7.1f}% {len(ww):>8,} {res[s]['windows_flagged_pct']:>7.0f}% "
              f"{'YES' if len(hit) else 'no':>9} {(f'{first:.0f}s' if first is not None else '-'):>11}")
    bm = (test_meta["Scenario"] == "benign").values
    bwin = tw[tw["scenario"] == "benign"]
    far = {"flow_far": float(flow_alert[bm].mean() * 100), "window_far": float(bwin["alert"].mean() * 100),
           "false_alarm_windows": int(bwin["alert"].sum()), "benign_windows": int(len(bwin))}
    print(f"benign: flow false alarms {far['flow_far']:.2f}% of {bm.sum():,} flows | host-windows flagged "
          f"{far['false_alarm_windows']} of {far['benign_windows']:,} ({far['window_far']:.2f}%)")
    return {"scenarios": res, "benign": far}


def main(base_csv, test_csv, scen_csv, out_prefix):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g_mean, g_std = L.parse_scaler()
    xb, sb, db, nb, mb = load_flows(base_csv, g_mean, g_std)
    xt, st, dt, nt, mt = load_flows(test_csv, g_mean, g_std)
    scen = pd.read_csv(scen_csv)
    cut_t = mb["FLOW_START"].quantile(FIT_FRAC)
    fit_mask = (mb["FLOW_START"] < cut_t).values
    cal_mask = ~fit_mask
    print(f"baseline {len(xb):,} flows ({fit_mask.sum():,} fit / {cal_mask.sum():,} held-out) | test {len(xt):,} flows")

    ae = AE(L.load_model(device), xb.shape[1]).to(device)

    # --- EMB: frozen checkpoint encoder + Isolation Forest on baseline embeddings
    eb = embeddings(ae, xb, sb, db, nb, device)
    et = embeddings(ae, xt, st, dt, nt, device)
    iforest = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(eb[fit_mask])
    emb_res = evaluate("EMB: frozen GNN-gate encoder + Isolation Forest", -iforest.score_samples(eb), mb, cal_mask,
                       -iforest.score_samples(et), mt, scen)

    # --- KNN: frozen checkpoint encoder; score = mean distance to the K nearest baseline-fit embeddings
    from sklearn.neighbors import NearestNeighbors
    K = 10
    nn_index = NearestNeighbors(n_neighbors=K).fit(eb[fit_mask])
    knn = lambda e: nn_index.kneighbors(e, n_neighbors=K)[0].mean(1)
    base_knn = knn(eb)  # held-out rows are not in the index; fit rows are scored only for window context
    knn_res = evaluate("KNN: frozen GNN-gate encoder, distance to nearest normal flows", base_knn, mb, cal_mask,
                       knn(et), mt, scen)

    # --- AE: self-supervised masked reconstruction fine-tune on the baseline-fit flows only
    fit_idx = np.flatnonzero(fit_mask)
    ei_fit = torch.from_numpy(np.stack([sb[fit_idx], db[fit_idx]])).to(device)
    x_fit = torch.from_numpy(xb[fit_idx]).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=LR)
    for ep in range(1, EPOCHS + 1):
        ae.train()
        perm = torch.randperm(len(fit_idx), device=device)
        tot = 0.0
        for s in range(0, len(perm), BATCH):
            b = perm[s:s + BATCH]
            node = ae.nodes(ei_fit, x_fit, nb)
            xb_b = x_fit[b]
            masked = xb_b * (torch.rand_like(xb_b) > MASK_FRAC)
            loss = ((ae(node, ei_fit[:, b], masked) - xb_b) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        if ep % 10 == 0 or ep == 1:
            print(f"  AE epoch {ep:>3}/{EPOCHS} | reconstruction MSE {tot / len(perm):.4f}")
    ae_res = evaluate("AE: GNN-gate encoder fine-tuned to reconstruct local benign flows", scores_ae(ae, xb, sb, db, nb, device),
                      mb, cal_mask, scores_ae(ae, xt, st, dt, nt, device), mt, scen)

    # Diagnostic: when do benign false alarms happen (before / during / after the attack period)?
    t_first, t_last = scen["start"].min(), scen["end"].max()
    ae_t = scores_ae(ae, xt, st, dt, nt, device)
    f_thr = float(np.quantile(scores_ae(ae, xb, sb, db, nb, device)[cal_mask], THRESH_Q))
    ben = (mt["Scenario"] == "benign").values
    ts = mt["FLOW_START"].values
    print("\nAE benign flow false alarms by phase:")
    for nm, m in [("before attacks", ts < t_first), ("during attacks", (ts >= t_first) & (ts <= t_last)),
                  ("after attacks", ts > t_last)]:
        sel = ben & m
        print(f"  {nm:<15} {sel.sum():>6,} benign flows | false alarms {(ae_t[sel] > f_thr).mean() * 100:6.2f}%")
    pd.DataFrame({"FLOW_START": ts, "Scenario": mt["Scenario"].values, "ae_score": ae_t}).to_csv(
        f"{out_prefix}_ae_flow_scores.csv", index=False)
    json.dump({"emb_iforest": emb_res, "emb_knn": knn_res, "masked_ae": ae_res}, open(f"{out_prefix}_report.json", "w"), indent=2, default=float)
    print(f"\nsaved {out_prefix}_report.json")


if __name__ == "__main__":
    main(*sys.argv[1:5])
