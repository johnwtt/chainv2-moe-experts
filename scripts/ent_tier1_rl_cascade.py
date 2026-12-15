"""
ent_tier1_rl_cascade.py -- Production 1,000+ host cascade for ModernBERT + ChainMoE:
  - Tier 1: Fast CPU LightGBM Pre-Filter (100k+ flows/s) dropping ~90% obvious benign
    while preserving >=99% attack recall (plus mandatory EDR ancestry bypass).
  - Tier 3: ChainMoE-RL Constrained Policy Head (3-way: BENIGN / SUSPECT / ALERT)
    trained with asymmetric cost-sensitive rewards + Lagrangian FAR constraint (< 1%)
    and ClickHouse idslab_ml.rl_feedback closed-loop schema + Shadow Promotion Gate.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from chainv2_moe.model import CLASSES, SPECIALISTS

RL_FEEDBACK_DDL = """
CREATE TABLE IF NOT EXISTS idslab_ml.rl_feedback (
    ts DateTime64(3, 'UTC') DEFAULT now64(3),
    capture LowCardinality(String),
    row_id UInt64,
    policy_version LowCardinality(String),
    state_json String,
    action UInt8,
    analyst_label LowCardinality(String),
    reward Float32
) ENGINE = MergeTree()
ORDER BY (capture, ts, row_id)
"""

# Behavioral-only tabular features for Tier-1 CPU pre-filter (zero IPs, hostnames, ports, or names)
TIER1_COLS = [
    "PROTOCOL", "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_PKTS",
    "ctx_flows", "ctx_same_svc", "ctx_dst_ports",
    "edr_seen", "edr_anc_out", "edr_tree_hosts", "edr_par_spawn", "edr_self_conns", "edr_age",
    "edr_in_seen", "edr_in_spawn", "edr_in_fanin", "edr_rem_anc",
]


class Tier1PreFilter:
    """Fast CPU LightGBM pre-filter to shed ~90% obvious benign before Tier-2 ModernBERT."""

    def __init__(self, target_pass_rate=0.10, seed=42):
        self.target_pass_rate = float(target_pass_rate)
        self.seed = int(seed)
        self.model = None
        self.threshold = 0.5
        self.cols = []

    def _matrix(self, df):
        return df.reindex(columns=self.cols, fill_value=-1).fillna(-1).to_numpy(dtype=np.float32)

    def fit(self, fit_df, cal_benign_df):
        import lightgbm as lgb

        self.cols = [c for c in TIER1_COLS if c in fit_df.columns]
        x_tr = self._matrix(fit_df)
        y_tr = (fit_df["family"].to_numpy() != "benign").astype(np.int32)
        self.model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        )
        self.model.fit(x_tr, y_tr)
        cal_scores = self.model.predict_proba(self._matrix(cal_benign_df))[:, 1]
        self.threshold = float(np.quantile(cal_scores, 1.0 - self.target_pass_rate, method="higher"))
        return self

    def route_mask(self, df):
        """Boolean mask of flows routed to Tier-2 ModernBERT (includes mandatory EDR ancestry bypass)."""
        scores = self.model.predict_proba(self._matrix(df))[:, 1]
        mask = scores >= self.threshold
        if "edr_anc_out" in df.columns:
            mask |= df["edr_anc_out"].to_numpy() == 1
        if "edr_rem_anc" in df.columns:
            mask |= df["edr_rem_anc"].to_numpy() == 1
        return mask, scores

    def benchmark(self, df):
        t0 = time.perf_counter()
        mask, _ = self.route_mask(df)
        dt = max(1e-6, time.perf_counter() - t0)
        fam = df["family"].to_numpy()
        ben = fam == "benign"
        att = ~ben
        return {
            "rows": int(len(df)),
            "throughput_flows_per_sec": round(len(df) / dt, 1),
            "benign_passed_pct": round(float(mask[ben].mean() * 100), 2) if ben.any() else 0.0,
            "benign_shed_pct": round(float((~mask[ben]).mean() * 100), 2) if ben.any() else 0.0,
            "attack_recall_passed_pct": round(float(mask[att].mean() * 100), 2) if att.any() else 0.0,
        }


def build_rl_state(probs, specs, edr_seen=None, host_surprise=None):
    """Build identity-free continuous RL state vector [N, 14]."""
    n = len(probs)
    p = np.asarray(probs, dtype=np.float32)
    ent = -(p * np.log(np.clip(p, 1e-7, 1.0))).sum(axis=1, keepdims=True)
    spec_cols = [np.asarray(specs[f], dtype=np.float32).reshape(n, 1) for f in SPECIALISTS]
    edr = np.zeros((n, 1), dtype=np.float32) if edr_seen is None else np.asarray(edr_seen, dtype=np.float32).reshape(n, 1)
    sur = np.zeros((n, 1), dtype=np.float32) if host_surprise is None else np.asarray(host_surprise, dtype=np.float32).reshape(n, 1)
    return np.hstack([p, ent, *spec_cols, edr, sur])


def compute_rewards(actions, families):
    """
    Asymmetric cost-sensitive SOC reward:
      actions: 0=BENIGN, 1=SUSPECT, 2=ALERT
    """
    a = np.asarray(actions, dtype=np.int64)
    fam = np.asarray(families, dtype=str)
    r = np.zeros(len(a), dtype=np.float32)
    is_ben = fam == "benign"
    is_hard = np.isin(fam, SPECIALISTS)
    is_att = ~is_ben

    r[is_ben & (a == 0)] = 1.0
    r[is_ben & (a == 1)] = -0.5
    r[is_ben & (a == 2)] = -20.0

    r[is_att & (a == 0)] = -15.0
    r[is_att & (a == 1)] = 3.0
    r[is_att & (~is_hard) & (a == 2)] = 10.0
    r[is_att & is_hard & (a == 2)] = 15.0
    return r


class ChainMoERLPolicy(nn.Module):
    """Lightweight constrained RL triage head (BENIGN / SUSPECT / ALERT) over ChainMoE outputs."""

    def __init__(self, state_dim=14, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, state):
        return self.net(state)


def train_rl_policy(states, families, target_far=0.01, epochs=40, lr=3e-3, seed=42):
    """Train ChainMoE-RL with expected-reward maximization + Lagrangian FAR constraint."""
    torch.manual_seed(seed)
    x = torch.tensor(states, dtype=torch.float32)
    fam = np.asarray(families, dtype=str)
    is_ben = torch.tensor(fam == "benign", dtype=torch.bool)
    # Exact reward table per row for all 3 actions [N, 3]
    r_table = torch.tensor(
        np.column_stack([compute_rewards(np.full(len(fam), act), fam) for act in (0, 1, 2)]),
        dtype=torch.float32,
    )

    policy = ChainMoERLPolicy(state_dim=x.shape[1])
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    lam = 5.0  # Lagrangian multiplier for FAR <= target_far

    for _ in range(epochs):
        logits = policy(x)
        probs = F.softmax(logits, dim=-1)
        exp_reward = (probs * r_table).sum(dim=-1).mean()
        ben_far = probs[is_ben, 2].mean() if is_ben.any() else torch.tensor(0.0)
        far_violation = F.relu(ben_far - target_far)
        entropy = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=-1).mean()
        loss = -exp_reward + lam * far_violation - 0.01 * entropy
        opt.zero_grad()
        loss.backward()
        opt.step()
        # Dual ascent on Lagrangian multiplier
        with torch.no_grad():
            lam = float(np.clip(lam + 20.0 * (float(ben_far) - target_far), 0.5, 200.0))

    policy.eval()
    return policy, lam


def promote_if_safe(policy, cal_states, max_far=0.01):
    """Shadow promotion gate: reject RL policy if held-out calibration benign FAR exceeds max_far."""
    with torch.no_grad():
        actions = policy(torch.tensor(cal_states, dtype=torch.float32)).argmax(dim=-1).numpy()
    cal_far = float((actions == 2).mean())
    suspect_rate = float((actions == 1).mean())
    return {
        "approved": bool(cal_far <= max_far),
        "cal_alert_far": round(cal_far, 5),
        "cal_suspect_rate": round(suspect_rate, 5),
        "max_far": max_far,
    }
