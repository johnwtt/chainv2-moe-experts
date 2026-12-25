"""
eval_capture.py -- score one capture with the lab's two default detectors, both trained on A + A2 only:
  BERT v4   bert_v2_eval.train_variant("v4") (the default detector)
  LightGBM  binary, eval_round2.lgbm()'s parameters
Reports detection per attack step and per attacking host (the IP a flow shares with the step's
attacker_ips, Caldera server excluded), and the false-alarm rate on the capture's benign flows, with
Wilson 95% CIs. Writes <cap>/eval_capture.csv and per-flow predictions to <cap>/preds.csv.
Optional training captures replace A + A2; outputs then get the suffix _tr-<names>.

Env BERT_SEED=<n> trains with that seed (suffix _s<n>). Env VARIANT=v4np swaps the BERT text for the port-free v4np (suffix _v4np on outputs).

<capture dir> may be a comma-separated list: the model is trained once and every capture is scored with it.
preds*.csv also holds the BERT's P(benign) per flow.

Usage: python3 eval_capture.py <capture dir>[,<capture dir>...] [training capture dir ...]
"""

import math
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

import bert_v2_eval as V
from flow_context import add_context

CALDERA = "172.30.0.5"


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def main(cap, *train):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = train or ("archive_caps/capA", "archive_caps/capA2")
    tag = "" if train == ("archive_caps/capA", "archive_caps/capA2") else \
        "_tr-" + "+".join(d.rstrip("/").split("/")[-1] for d in train)
    frames = [pd.read_csv(f"{d}/lab_flows.csv", low_memory=False) for d in train]
    tr = pd.concat(frames, ignore_index=True)
    variant = os.environ.get("VARIANT", "v4")
    if variant != "v4":
        tag += "_" + variant
    if "BERT_SEED" in os.environ:                  # bert_v2_eval reads the same variable
        tag += "_s" + os.environ["BERT_SEED"]
    if V.DROP:                                     # env BERT_DROP / BERT_PERTURB, read by bert_v2_eval
        tag += "_drop-" + "+".join(V.DROP)
    if V.PERTURB:
        tag += f"_pert{V.PERTURB:g}"
    if V.EDR:
        tag += "_edr"
    model, tok, classes = V.train_variant(variant, tr, pd.concat([add_context(f) for f in frames], ignore_index=True), device)
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, class_weight="balanced",
                  random_state=42, verbose=-1)
    gbm = lgb.LGBMClassifier(**params).fit(tr[V.E.FEATURES], (tr["Scenario"] != "benign").astype(int))
    for c in cap.split(","):                       # several test captures share one trained model
        score(c.rstrip("/"), tag, variant, model, tok, classes, gbm, device)


def score(cap, tag, variant, model, tok, classes, gbm, device):
    te = pd.read_csv(f"{cap}/lab_flows.csv", low_memory=False)
    p = V.predict_proba(model, tok, variant, (te if V.EDR else te[V.E.FEATURES]), add_context(te), device)
    pred = {f"BERT {variant}": p.argmax(1) != classes.index("benign"),
            "LightGBM": gbm.predict(te[V.E.FEATURES]).astype(bool)}
    # P(benign) is kept next to the flags so ROC curves and thresholds can be computed later
    pd.DataFrame({**pred, f"BERT {variant} p_benign": p[:, classes.index("benign")].round(5)}).to_csv(
        f"{cap}/preds{tag}.csv", index=False)
    att = (te["Scenario"] != "benign").to_numpy()
    scen = pd.read_csv(f"{cap}/scenarios.csv")
    hosts = {r["name"]: set(r["attacker_ips"].split()) - {CALDERA} for _, r in scen.iterrows()}
    src = [((set(hosts.get(s, ())) & {a, b}) or {"?"}).pop() if s != "benign" else ""
           for s, a, b in zip(te["Scenario"], te["IPV4_SRC_ADDR"].astype(str), te["IPV4_DST_ADDR"].astype(str))]
    te["attacker_host"] = src

    rows = []

    def add(group, key, det, k, n):
        lo, hi = wilson(k, n)
        rows.append({"group": group, "key": key, "detector": det, "k": k, "n": n,
                     "pct": 100 * k / n if n else float("nan"), "ci_lo": lo, "ci_hi": hi})

    for det, pr in pred.items():
        add("all", "attack recall", det, int((pr & att).sum()), int(att.sum()))
        add("all", "benign FAR", det, int((pr & ~att).sum()), int((~att).sum()))
        for s in sorted(set(te["Scenario"]) - {"benign"}):
            m = (te["Scenario"] == s).to_numpy()
            add("step", s, det, int((pr & m).sum()), int(m.sum()))
        for h in sorted(set(src) - {""}):
            m = (te["attacker_host"] == h).to_numpy()
            add("attacker host", h, det, int((pr & m).sum()), int(m.sum()))
    r = pd.DataFrame(rows)
    r.to_csv(f"{cap}/eval_capture{tag}.csv", index=False)
    w = r.pivot_table(index=["group", "key"], columns="detector", values="pct", aggfunc="first")
    n = r.drop_duplicates(["group", "key"]).set_index(["group", "key"])["n"]
    pd.set_option("display.width", 200)
    print(w.join(n).to_string(float_format=lambda v: f"{v:.2f}"))
    print("EVAL_CAPTURE_DONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
