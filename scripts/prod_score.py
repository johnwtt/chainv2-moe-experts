"""
prod_score.py -- score production-benign NF-v2 CSV files with a saved ChainMoE v2 checkpoint, without ClickHouse.

Each CSV is one capture window. Context features are computed on ALL its flows; only then are flows sampled for
inference: every flow of a host with at most --host-cap flows, and --host-cap random flows of a busier host.
Column `weight` (host flows / scored flows) restores the true flow mix; the alert count of a capped host is a
lower bound. The dump has the columns of the trainer's *.scores.csv.gz plus weight and window.

Usage: python3 prod_score.py <checkpoint dir> <out.csv.gz> <window.csv> [...] [--host-cap 1000]
"""
import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import ent_ch_chainmoe_eval as EV
import ent_chainmoe as CM
import mldb
from chainv2_moe.model import CLASSES
from edr_experiment import gpu_guard


def read_window(path):
    raw = pd.read_csv(path, low_memory=False)
    df = pd.DataFrame(index=raw.index)
    for c in mldb.NETFLOW:
        if c.startswith("IPV4_") and c.endswith("ADDR"):
            df[c] = raw[c].astype(str)
        else:
            df[c] = pd.to_numeric(raw[c], errors="coerce").fillna(0) if c in raw else 0
            if c not in mldb.FLOAT:
                df[c] = df[c].astype(np.int64)
    df["FLOW_START"] = raw["FLOW_START"].astype(float)
    for c in mldb.EDR + mldb.LAT:
        df[c] = 0 if c in mldb.SEEN else -1
    df["family"], df["capture"] = "benign", Path(path).stem
    df[V.CTX_COLS] = B.causal_context(df).to_numpy()
    if B.LONG:
        df[B.CTX_LONG_COLS] = B.add_context_long(df)[B.CTX_LONG_COLS].to_numpy()
    return df


def cap_hosts(df, cap):
    """At most `cap` random flows per source host; `weight` restores the host's true flow count."""
    rank = pd.Series(np.random.default_rng(42).random(len(df)), index=df.index).groupby(df["IPV4_SRC_ADDR"]).rank()
    size = df.groupby("IPV4_SRC_ADDR")["PROTOCOL"].transform("size")
    return df.assign(weight=np.maximum(1.0, size / cap))[rank <= cap].reset_index(drop=True)


def is_reserved_host(src):
    """A fixed fifth of the production source hosts, never used for training or calibration."""
    return np.array([zlib.crc32(str(h).encode()) % 5 == 0 for h in src], dtype=bool)


def decide(p, s, pol, spec):
    """The decision rule of EV.score_dataset, which itself needs attack rows to report recall."""
    att = p.copy()
    att[:, CLASSES.index("benign")] = -1.0
    fam = np.asarray(CLASSES)[att.argmax(axis=1)]
    g = 1.0 - p[:, CLASSES.index("benign")] >= pol["global_threshold"]
    margin = np.stack([s[f] - pol["specialist_thresholds"][f] for f in spec], axis=1)
    hit = margin.max(axis=1) >= 0
    fam = np.where(~g & hit, np.asarray(spec)[margin.argmax(axis=1)], fam)
    return g | hit, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("out")
    ap.add_argument("windows", nargs="+")
    ap.add_argument("--host-cap", type=int, default=1000)
    a = ap.parse_args()
    gpu_guard()
    pol = json.loads((a.ckpt / "policy.json").read_text())
    B.LONG, B.MAXLEN = pol["long"], pol["maxlen"]
    spec = tuple(pol["specialists"])
    tok = AutoTokenizer.from_pretrained(a.ckpt)
    model = CM.EncoderChainMoE(pol["encoder"]).to("cuda")
    model.load_state_dict(torch.load(a.ckpt / "weights.pt", map_location="cuda"))
    model.eval()
    parts = []
    for path in a.windows:
        t = time.time()
        df = read_window(path)
        n = len(df)
        df = cap_hosts(df, a.host_cap)
        t2 = time.time()
        p, s = EV.infer_with_specialists(model, tok, df, tuple(pol["drop"]), "cuda", specialists=spec)
        flag, fam = decide(p, s, pol, spec)
        d = df[["family", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "FLOW_START", "weight"]].copy()
        # %.6g would round epoch seconds to ~3 h and break per-incident windows
        d["FLOW_START"] = d["FLOW_START"].map("{:.3f}".format)
        d["window"], d["flag"], d["pred_family"] = Path(path).stem, flag, fam
        d["g_score"] = 1.0 - p[:, CLASSES.index("benign")]
        for f in spec:
            d[f"s_{f}"] = s[f]
        parts.append(d)
        print(f"SCORED {path} flows {n} scored {len(d)} FAR {np.average(flag, weights=d.weight):.4f} "
              f"context {t2 - t:.0f}s infer {time.time() - t2:.0f}s", flush=True)
        pd.concat(parts).to_csv(a.out + ".tmp", index=False, float_format="%.6g", compression="gzip")
    os.replace(a.out + ".tmp", a.out)
    print("PROD_SCORE_DONE", flush=True)


if __name__ == "__main__":
    main()
