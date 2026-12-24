"""
eval_f1.py -- per-class F1 of a detector from its per-flow dump, per flow and per incident.

Input: a *.scores.csv.gz dump with columns family, IPV4_SRC_ADDR, IPV4_DST_ADDR, FLOW_START, flag, pred_family
(written by ent_chainmoe.py / ent_chainmoe_v2.py). The decision of each flow is pred_family when flag is set,
otherwise benign. The dump's `flag` is used as written (scores in the CSV are rounded and can tie a threshold).

Per flow: precision / recall / F1 for every class, macro-F1 over the classes.
Per incident: unit = (host, 15-minute window); host = the flow's source when it is a lab address, else its
destination (spoofed L2 sources). A unit is a true incident of family f when it holds at least one flow of f; it
is a predicted incident of f when at least one of its flows is decided as f. Benign units hold no attack flow;
a benign unit is predicted benign when none of its flows raised an alert.

Usage: python3 eval_f1.py <dump.csv.gz> [...] [--window 900] [--json out.json]
"""
import argparse
import json

import numpy as np
import pandas as pd

CLASSES = ["benign", "brute_force", "c2_tasking_beacon", "exfiltration", "exploitation", "l2_attack",
           "lateral_movement", "recon_scan"]
LAB = ("10.20.0.", "203.0.113.", "172.30.", "10.99.0.")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def per_flow(y, d):
    rows = {}
    for c in CLASSES:
        tp = int(((d == c) & (y == c)).sum()); fp = int(((d == c) & (y != c)).sum()); fn = int(((d != c) & (y == c)).sum())
        p, r, f = prf(tp, fp, fn)
        rows[c] = {"n": int((y == c).sum()), "pred": int((d == c).sum()), "precision": p, "recall": r, "f1": f}
    return rows


def per_incident(df, y, d, window):
    src = df["IPV4_SRC_ADDR"].astype(str)
    host = np.where(src.str.startswith(LAB), src, df["IPV4_DST_ADDR"].astype(str))
    unit = pd.Series(host + "|" + (df["FLOW_START"].astype(float) // window).astype(int).astype(str))
    true_sets = {c: set(unit[y == c]) for c in CLASSES if c != "benign"}
    pred_sets = {c: set(unit[d == c]) for c in CLASSES if c != "benign"}
    attacked = set().union(*true_sets.values())
    alerted = set().union(*pred_sets.values())
    units = set(unit)
    rows = {}
    for c in CLASSES:
        if c == "benign":
            t = units - attacked; pr = units - alerted
        else:
            t, pr = true_sets[c], pred_sets[c]
        tp, fp, fn = len(t & pr), len(pr - t), len(t - pr)
        p, r, f = prf(tp, fp, fn)
        rows[c] = {"n": len(t), "pred": len(pr), "precision": p, "recall": r, "f1": f}
    return rows


def show(title, rows):
    print(f"\n{title}")
    print(f"  {'class':18s} {'n':>8s} {'pred':>8s} {'prec':>6s} {'rec':>6s} {'F1':>6s}")
    for c, v in rows.items():
        mark = "" if v["f1"] >= 0.8 else "  <0.80"
        print(f"  {c:18s} {v['n']:8d} {v['pred']:8d} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f}{mark}")
    print(f"  {'macro-F1':18s} {'':8s} {'':8s} {'':6s} {'':6s} {np.mean([v['f1'] for v in rows.values()]):6.3f}"
          f"   min {min(v['f1'] for v in rows.values()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--window", type=float, default=900.0)
    ap.add_argument("--json")
    args = ap.parse_args()
    out = {}
    for path in args.dumps:
        df = pd.read_csv(path, usecols=["family", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_START", "flag", "pred_family"],
                         low_memory=False)
        y = df["family"].to_numpy()
        d = np.where(df["flag"].to_numpy(bool), df["pred_family"].to_numpy(), "benign")
        out[path] = {"per_flow": per_flow(y, d), "per_incident": per_incident(df, y, d, args.window)}
        print(f"=== {path}")
        show("per flow", out[path]["per_flow"])
        show(f"per incident (host x {args.window / 60:.0f}-min window)", out[path]["per_incident"])
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
