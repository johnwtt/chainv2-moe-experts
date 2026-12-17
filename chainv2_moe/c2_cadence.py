"""
c2_cadence.py -- Modular V4 causal pair-cadence & byte-uniformity C2 Beacon Specialist.

Computes strictly causal (trailing-window, zero future leakage) statistical periodicity
and payload-uniformity features per (src_ip, dst_ip, dst_port) session without ever
feeding IPs or ports into the model. Designed as a plug-in specialist alongside
ModernBERT + ChainMoE to catch edr_seen=0 / low-and-slow TLS C2 beacons.
"""

from __future__ import annotations

import json
import pickle
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

CADENCE_COLS = [
    "pair_n",
    "pair_gap_last",
    "pair_gap_mean",
    "pair_gap_std",
    "pair_gap_cv",
    "pair_bi_cv",
    "pair_bo_cv",
    "pair_dur_cv",
    "pair_edr_rate",
    "pair_anc_rate",
]

FLOW_COLS = [
    "PROTOCOL",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
    "edr_seen",
    "edr_anc_out",
    "edr_self_conns",
]

FEATURE_COLS = CADENCE_COLS + FLOW_COLS


def extract_causal_pair_cadence(df: pd.DataFrame, window_s: float = 900.0) -> np.ndarray:
    """
    Single O(N) chronological pass returning [N, len(CADENCE_COLS)] float32 matrix.
    Strictly causal: row i only sees flows from the same (src_ip, dst_ip, dst_port)
    in [t_i - window_s, t_i] that arrived at or before row i.
    """
    n = len(df)
    out = np.zeros((n, len(CADENCE_COLS)), dtype=np.float32)
    if n == 0:
        return out

    src = df["IPV4_SRC_ADDR"].astype(str).to_numpy()
    dst = df["IPV4_DST_ADDR"].astype(str).to_numpy()
    dport = df["L4_DST_PORT"].to_numpy(dtype=np.int64) if "L4_DST_PORT" in df.columns else np.zeros(n, dtype=np.int64)
    ts = df["FLOW_START"].to_numpy(dtype=np.float64)
    bi = df["IN_BYTES"].to_numpy(dtype=np.float64) if "IN_BYTES" in df.columns else np.zeros(n, dtype=np.float64)
    bo = df["OUT_BYTES"].to_numpy(dtype=np.float64) if "OUT_BYTES" in df.columns else np.zeros(n, dtype=np.float64)
    dur = df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64) if "FLOW_DURATION_MILLISECONDS" in df.columns else np.zeros(n, dtype=np.float64)
    edr = (df["edr_seen"].to_numpy(dtype=np.float64) > 0).astype(np.float64) if "edr_seen" in df.columns else np.zeros(n, dtype=np.float64)
    anc = (df["edr_anc_out"].to_numpy(dtype=np.float64) > 0).astype(np.float64) if "edr_anc_out" in df.columns else np.zeros(n, dtype=np.float64)

    order = np.argsort(ts, kind="mergesort")
    # Per-pair rolling deque of (t, bi, bo, dur, edr, anc)
    hist: dict[tuple[str, str, int], deque] = {}

    for idx in order:
        key = (src[idx], dst[idx], int(dport[idx]))
        t = ts[idx]
        q = hist.get(key)
        if q is None:
            q = deque(maxlen=64)
            hist[key] = q
        while q and (t - q[0][0]) > window_s:
            q.popleft()

        gap_last = (t - q[-1][0]) if q else -1.0
        q.append((t, bi[idx], bo[idx], dur[idx], edr[idx], anc[idx]))
        k = len(q)

        if k >= 2:
            ts_w = np.fromiter((x[0] for x in q), dtype=np.float64, count=k)
            gaps = np.diff(ts_w)
            g_mean = float(gaps.mean())
            g_std = float(gaps.std()) if len(gaps) > 1 else 0.0
            g_cv = (g_std / g_mean) if (len(gaps) > 1 and g_mean > 1e-6) else -1.0

            bi_w = np.fromiter((x[1] for x in q), dtype=np.float64, count=k)
            bo_w = np.fromiter((x[2] for x in q), dtype=np.float64, count=k)
            du_w = np.fromiter((x[3] for x in q), dtype=np.float64, count=k)
            bi_cv = float(bi_w.std() / max(1.0, bi_w.mean()))
            bo_cv = float(bo_w.std() / max(1.0, bo_w.mean()))
            du_cv = float(du_w.std() / max(1.0, du_w.mean()))
        else:
            g_mean, g_std, g_cv = -1.0, -1.0, -1.0
            bi_cv, bo_cv, du_cv = -1.0, -1.0, -1.0

        edr_rate = sum(x[4] for x in q) / k
        anc_rate = sum(x[5] for x in q) / k
        out[idx] = (k, gap_last, g_mean, g_std, g_cv, bi_cv, bo_cv, du_cv, edr_rate, anc_rate)

    return out


def build_cadence_features(df: pd.DataFrame, window_s: float = 900.0) -> np.ndarray:
    """Combine causal pair-cadence features with identity-free per-flow behavioral columns."""
    cad = extract_causal_pair_cadence(df, window_s=window_s)
    flow_mat = df.reindex(columns=FLOW_COLS, fill_value=-1.0).fillna(-1.0).to_numpy(dtype=np.float32)
    return np.hstack([cad, flow_mat])


class C2CadenceSpecialist:
    """Plug-in LightGBM C2 Beacon Specialist calibrated strictly on held-out cal_benign."""

    def __init__(self, window_s: float = 900.0, seed: int = 42):
        self.window_s = float(window_s)
        self.seed = int(seed)
        self.model = None
        self.threshold = 0.99
        self.meta: dict = {}

    def fit(
        self,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        x_cal_benign: np.ndarray,
        *,
        cal_q: float = 0.9985,
    ) -> dict:
        import lightgbm as lgb

        self.model = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=self.seed,
            n_jobs=4,
            verbose=-1,
        )
        self.model.fit(x_fit, y_fit)
        cal_scores = self.score(x_cal_benign)
        self.threshold = float(np.quantile(cal_scores, float(cal_q), method="higher"))
        self.meta = {
            "family": "c2_tasking_beacon",
            "window_s": self.window_s,
            "cal_q": float(cal_q),
            "threshold": self.threshold,
            "cal_far": round(float((cal_scores >= self.threshold).mean()), 6),
            "n_pos": int((y_fit == 1).sum()),
            "n_neg": int((y_fit == 0).sum()),
            "n_cal_benign": int(len(x_cal_benign)),
        }
        return self.meta

    def score(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1].astype(np.float64)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sc = self.score(x)
        return sc >= self.threshold, sc

    def save(self, directory: str | Path, name: str = "c2_cadence") -> tuple[Path, Path]:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        pkl_p = d / f"{name}.pkl"
        meta_p = d / f"{name}.json"
        with open(pkl_p, "wb") as f:
            pickle.dump({"model": self.model, "window_s": self.window_s, "threshold": self.threshold, "meta": self.meta}, f)
        meta_p.write_text(json.dumps(self.meta, indent=2))
        return pkl_p, meta_p

    @classmethod
    def load(cls, directory: str | Path, name: str = "c2_cadence") -> "C2CadenceSpecialist":
        d = Path(directory)
        with open(d / f"{name}.pkl", "rb") as f:
            obj = pickle.load(f)
        inst = cls(window_s=obj["window_s"])
        inst.model = obj["model"]
        inst.threshold = float(obj["threshold"])
        inst.meta = obj["meta"]
        return inst
