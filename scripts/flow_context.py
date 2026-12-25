"""
flow_context.py -- causal host-context counts for each flow (used by the BERT v4 text and by
Counterfit). Pure numpy/pandas so it also runs inside the Python 3.8 Counterfit image.
"""

import numpy as np
import pandas as pd

CTX_WINDOW = 10.0
CTX_COLS = ["ctx_flows", "ctx_same_svc", "ctx_dst_ports"]


def _trailing_count(keys, t, window):
    """For each row: number of rows with the same key whose time is in [t - window, t] (includes itself)."""
    out = np.empty(len(t), dtype=np.int64)
    order = np.lexsort((t, keys))
    k_sorted, t_sorted = keys[order], t[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s0, e0 in zip(starts, ends):
        ts = t_sorted[s0:e0]
        out[order[s0:e0]] = np.arange(1, len(ts) + 1) - np.searchsorted(ts, ts - window, side="left")
    return out


def add_context(df, window=CTX_WINDOW):
    """Per flow, counts over the same source's flows that STARTED in the previous `window` seconds."""
    t = df["FLOW_START"].to_numpy(float)
    src = pd.factorize(df["IPV4_SRC_ADDR"])[0]
    svc = pd.factorize(df["IPV4_SRC_ADDR"] + ">" + df["IPV4_DST_ADDR"] + ":" + df["L4_DST_PORT"].astype(str))[0]
    out = pd.DataFrame(index=df.index)
    out["ctx_flows"] = _trailing_count(src, t, window)
    out["ctx_same_svc"] = _trailing_count(svc, t, window)
    bucket = np.floor(t / window)
    out["ctx_dst_ports"] = df.groupby([df["IPV4_SRC_ADDR"], bucket])["L4_DST_PORT"].transform("nunique").to_numpy()
    return out


# ── Long-horizon context (BERT v5) ───────────────────────────────────────────
# v4 sees only the last 10 s, so a slow or periodic attacker (C2 beaconing every few minutes, exfil spread
# out in time) looks like isolated benign flows. These counts look back up to an hour, still causally
# (only flows that STARTED before or with this one).
CTX_LONG_COLS = ["ctx60_flows", "ctx600_flows", "ctx600_same_svc", "ctx3600_same_svc", "ctx600_dst_hosts",
                 "ctx_svc_gap_cv"]


def _trailing_distinct(keys, vals, t, window):
    """For each row: number of distinct vals among rows with the same key in [t - window, t]."""
    out = np.empty(len(t), dtype=np.int64)
    order = np.lexsort((t, keys))
    k_sorted, t_sorted, v_sorted = keys[order], t[order], vals[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s0, e0 in zip(starts, ends):
        ts, vs = t_sorted[s0:e0], v_sorted[s0:e0]
        counts, lo = {}, 0
        for i in range(len(ts)):
            counts[vs[i]] = counts.get(vs[i], 0) + 1
            while ts[lo] < ts[i] - window:
                c = counts[vs[lo]] - 1
                if c:
                    counts[vs[lo]] = c
                else:
                    del counts[vs[lo]]
                lo += 1
            out[order[s0 + i]] = len(counts)
    return out


def _gap_cv(keys, t, last=6):
    """Beacon regularity: 100 x coefficient of variation of the last `last` gaps between consecutive flows of
    the same key (src -> dst:port), up to this flow; 999 when fewer than 3 gaps exist."""
    out = np.full(len(t), 999, dtype=np.int64)
    order = np.lexsort((t, keys))
    k_sorted, t_sorted = keys[order], t[order]
    starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 4:
            continue
        gaps = np.diff(t_sorted[s0:e0])
        for i in range(3, len(gaps) + 1):
            g = gaps[max(0, i - last):i]
            m = g.mean()
            out[order[s0 + i]] = min(999, int(round(100 * g.std() / m))) if m > 0 else 0
    return out


def add_context_long(df):
    """add_context() plus the long-horizon counts of CTX_LONG_COLS (all causal)."""
    out = add_context(df)
    t = df["FLOW_START"].to_numpy(float)
    src = pd.factorize(df["IPV4_SRC_ADDR"])[0]
    svc = pd.factorize(df["IPV4_SRC_ADDR"] + ">" + df["IPV4_DST_ADDR"] + ":" + df["L4_DST_PORT"].astype(str))[0]
    dst = pd.factorize(df["IPV4_DST_ADDR"])[0]
    out["ctx60_flows"] = _trailing_count(src, t, 60.0)
    out["ctx600_flows"] = _trailing_count(src, t, 600.0)
    out["ctx600_same_svc"] = _trailing_count(svc, t, 600.0)
    out["ctx3600_same_svc"] = _trailing_count(svc, t, 3600.0)
    out["ctx600_dst_hosts"] = _trailing_distinct(src, dst, t, 600.0)
    out["ctx_svc_gap_cv"] = _gap_cv(svc, t)
    return out
