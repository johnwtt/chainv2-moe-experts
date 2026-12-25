"""
v10.py -- run the v9 tools with the v10 data rules, without changing them. (Claude)

  python3 v10.py train <ent_chainmoe_v2.py arguments>
  python3 v10.py score <checkpoint> ent/<run>/<feed> [...]
  python3 v10.py prod  <prod_score.py arguments>
Env: HIST=1 adds the flow history (ent_hist.py) to the input text, HIST=0 keeps the v9 text; V10_BATCH (default 32);
SILENCE=1 scores as if no EDR agent reported anything (EDR silencing): no EDR features, history from flows only.

Rules added to training on the Caldera captures (focus runs):
  * attack rows are drawn evenly over the technique variants of a family (DNS alone is most exfiltration flows),
    a row at most MAX_REPEAT times;
  * alert thresholds never go below FLOOR (logit 4, probability 0.982). Benign calibration flows are so easy that their
    quantile alone put thresholds near probability 0.02 and FAR at 2.6%; the value was chosen on netTest1/netTest2;
  * benign-labelled flows without EDR match on a victim host during its incident are left out: the label comes from
    the process, so without EDR such a flow may be an attack flow.
"""
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

import bert_v2_eval as V
import ent_bert as B
import ent_ch_chainmoe_eval as EV
import ent_chainmoe as CM
import ent_chainmoe_v2 as V2
import ent_hist as H
import mldb
import prod_score as P
import train_from_clickhouse as TCH

HIST, MAX_REPEAT = os.environ["HIST"] == "1", 10
FLOOR = 4.0
SILENCE = os.environ.get("SILENCE") == "1"
V.BATCH = int(os.environ.get("V10_BATCH", "32"))


def suspect(df, cap):
    path = f"{cap.rsplit('/', 1)[0]}/incidents.jsonl"
    out = np.zeros(len(df), bool)
    if os.path.exists(path):
        t, src = df["FLOW_START"].to_numpy(float), df["IPV4_SRC_ADDR"].to_numpy()
        open_label = (df["family"] == "benign").to_numpy() & (df["edr_seen"] != 1).to_numpy()
        for line in open(path):
            x = json.loads(line)
            out |= open_label & (src == x["host"]) & (t >= x["t0"] - 5) & (t <= x["t1"] + 30)
    return out


_calibrate = EV.calibrate_union_thresholds


def calibrate(*a, **k):
    g, specs, far = _calibrate(*a, **k)
    return max(g, float(1 / (1 + np.exp(-FLOOR)))), {f: max(t, FLOOR) for f, t in specs.items()}, far


_load, _split, _window, _sample = TCH.load_capture, B.holdout_split, P.read_window, CM.sample_large


def load_capture(cap, provenance):
    df = _load(cap, provenance)
    df["suspect"] = suspect(df, cap)
    if SILENCE:
        for c in mldb.EDR + mldb.LAT:
            df[c] = 0 if c in mldb.SEEN else -1
        if HIST:
            df["hist_id"] = H.register(H.encode(df))
        return df
    if HIST:
        _, run, feed = cap.split("/")
        df["hist_id"] = (H.attach(df, cap) if os.path.exists(f"{H.OUT}/{run}_{feed}.npy") else H.register(H.encode(df)))
    return df


def holdout_split(d, seed):
    print(f"V10 left out {int(d['suspect'].sum())} benign-labelled flows without EDR on victims during incidents", flush=True)
    return _split(d[~d["suspect"].astype(bool)], seed)


def read_window(path):
    df = _window(path)
    df["suspect"] = False
    if HIST:
        df["hist_id"] = H.register(H.encode(df))
    return df


def sample_large(d, benign_n, attack_cap, rng):
    return _sample(d, benign_n, attack_cap, rng) if len(d) else d


def focus_rows(focus, attack_cap, share, rng):
    parts = [focus[focus["family"] == "benign"]]
    for fam, g in focus[focus["family"] != "benign"].groupby("family"):
        variants = [v for _, v in g.groupby(g["Scenario"].str.split("-", n=1).str[-1])]
        want = int(attack_cap * share) // len(variants)
        for v in variants:
            n = min(want, MAX_REPEAT * len(v))
            whole, rest = divmod(n, len(v))
            parts.append(pd.concat([v] * whole + [v.iloc[rng.choice(len(v), rest, replace=False)]]))
            print(f"V10 {fam}/{v['Scenario'].iloc[0].split('-', 1)[-1]}: {len(v)} flows -> {n}", flush=True)
    return pd.concat(parts)


TCH.load_capture, B.holdout_split, P.read_window = load_capture, holdout_split, read_window
CM.sample_large, V2.focus_rows = sample_large, focus_rows
EV.calibrate_union_thresholds = calibrate
if HIST:
    H.install(B)

mode, sys.argv = sys.argv[1], [sys.argv[0]] + sys.argv[2:]
if mode == "train":
    V2.main()
elif mode == "prod":
    P.main()
elif mode == "score":
    runpy.run_path("score_caps.py", run_name="__main__")
else:
    raise SystemExit(f"unknown mode {mode}")
