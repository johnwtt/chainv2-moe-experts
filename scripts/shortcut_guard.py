"""
shortcut_guard.py -- shortcut-learning mitigation framework for the behavioural detector (BERT v4 text over
NetFlow + host context + EDR behaviour). Four layers; each produces a PASS / WARN / FAIL line in one report card.

  1. Data audit (before training): can the label be predicted from attributes that must NOT carry it?
       nuisance probe   LightGBM on each nuisance attribute alone (and all together), grouped 5-fold CV by
                        capture/host: ROC-AUC attack-vs-benign and macro-AUC over attack families
       twin coverage    share of each family's flows whose nuisance signature (zones, service, TTL, sensor)
                        also occurs in benign traffic -- a family with no benign twin can be learned by its
                        context instead of its behaviour
  2. Representation policy: the text never contains identities (IPs, MACs, hostnames, process names, paths,
     command lines); ports and TTL are the known lab shortcuts and are tested in 3.
  3. Counterfactual invariance (after training): change one nuisance attribute to a value drawn from benign
     traffic and measure how many flags flip and how much family recall moves.
  4. Split protocols: leave-one-family-out, leave-one-scenario-out, cross-sensor (SPAN -> ERSPAN), cross-zone
     (internal-only training -> external test) and cross-capture; splits() yields them, the trainer runs them.
  Training-side mitigation (applied when a check fails): nuisance_augment() resamples nuisance attributes from
  the pooled benign distribution for a share of every class; group_balance() samples equally per
  (family, zone, sensor) cell.

Nuisance attributes (NUISANCE below) are lab/deployment facts, not behaviour: TTL (hop count from the sensor),
raw ports, source/destination zone (internet / LAN / old lab), the sensor (span / erspan), capture id, hour,
TCP window (OS image), EDR coverage (edr_seen). Family labels come from scenarios.csv's "family" column when
present (enterprise lab), else attack_families.SCENARIO_FAMILY.

Thresholds (fixed before any run): probe AUC >= 0.80 FAIL, >= 0.65 WARN; twin coverage < 0.05 FAIL, < 0.20 WARN;
counterfactual flip rate >= 0.10 FAIL, >= 0.03 WARN.

Usage:
  python3 shortcut_guard.py audit <capture dir> [...]      data audit (layer 1), writes <first dir>/shortcut_audit.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

AUC_FAIL, AUC_WARN = 0.80, 0.65
COV_FAIL, COV_WARN = 0.05, 0.20
FLIP_FAIL, FLIP_WARN = 0.10, 0.03

ZONES = (("203.0.113.", "internet"), ("10.20.0.", "lan"), ("172.30.", "oldlab"))


def zone(ip):
    ip = pd.Series(ip).astype(str)
    out = pd.Series("other", index=ip.index)
    for prefix, name in ZONES:
        out[ip.str.startswith(prefix)] = name
    return out


NUISANCE = {   # name -> (columns needed, function frame -> Series of comparable values)
    "ttl":       (["MIN_TTL", "MAX_TTL"], lambda d: d["MIN_TTL"].astype(str) + "/" + d["MAX_TTL"].astype(str)),
    "dst_port":  (["L4_DST_PORT"], lambda d: d["L4_DST_PORT"]),
    "src_port":  (["L4_SRC_PORT"], lambda d: d["L4_SRC_PORT"]),
    "src_zone":  (["IPV4_SRC_ADDR"], lambda d: zone(d["IPV4_SRC_ADDR"]).to_numpy()),
    "dst_zone":  (["IPV4_DST_ADDR"], lambda d: zone(d["IPV4_DST_ADDR"]).to_numpy()),
    "sensor":    (["sensor"], lambda d: d["sensor"]),
    "capture":   (["capture"], lambda d: d["capture"]),
    "hour":      (["FLOW_START"], lambda d: (d["FLOW_START"].astype(float) // 3600 % 24).astype(int)),
    "tcp_win":   (["TCP_WIN_MAX_IN"], lambda d: d["TCP_WIN_MAX_IN"]),
    "edr_seen":  (["edr_seen"], lambda d: d["edr_seen"]),
}
TWIN_KEY = ("src_zone", "dst_zone", "dst_port", "ttl", "sensor")
# which nuisance attributes the model's text can see (bert_v2_eval v4; v4np replaces both port numbers by
# svc/eph; EDR words only with BERT_EDR=1). A FAIL on an attribute outside the text is a dataset bias to fix in
# the lab design, not something the detector can learn directly; a FAIL inside the text needs mitigation.
IN_TEXT = {"ttl": "yes", "dst_port": "v4 only", "src_port": "v4 only (log2 bin)", "tcp_win": "yes (log2 bin)",
           "edr_seen": "with EDR", "src_zone": "no", "dst_zone": "no", "sensor": "no", "capture": "no", "hour": "no"}


def load(caps):
    """Concatenate <cap>/lab_flows.csv with capture id and family columns."""
    from attack_families import SCENARIO_FAMILY
    frames = []
    for c in caps:
        d = pd.read_csv(f"{c}/lab_flows.csv", low_memory=False)
        # capture id = <run>/<feed> for enterprise-lab feeds (ent/<run>/span), else the directory name; the
        # run is what groups the CV folds, so the SPAN and ERSPAN copies of a flow never sit on both sides
        parts = c.rstrip("/").split("/")
        d["capture"] = "/".join(parts[-2:]) if parts[-1] in ("span", "erspan") else parts[-1]
        d["run"] = parts[-2] if parts[-1] in ("span", "erspan") else parts[-1]
        fam = dict(SCENARIO_FAMILY)
        sc = f"{c}/scenarios.csv"
        if os.path.exists(sc):
            s = pd.read_csv(sc)
            if "family" in s:
                fam.update(dict(zip(s["name"], s["family"])))
        unknown = set(d["Scenario"]) - set(fam)
        if unknown:
            raise SystemExit(f"{c}: scenarios without a family: {sorted(unknown)}")
        d["family"] = d["Scenario"].map(fam)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def nuisance_frame(d):
    """One column per nuisance attribute available in d (categorical codes)."""
    cols = {}
    for name, (need, fn) in NUISANCE.items():
        if all(c in d for c in need):
            cols[name] = pd.Series(np.asarray(fn(d)), index=d.index).astype(str)
    return pd.DataFrame(cols, index=d.index)


def _grade(v, fail, warn, higher_is_bad=True):
    if v != v:
        return "N/A"
    bad = (v >= fail, v >= warn) if higher_is_bad else (v < fail, v < warn)
    return "FAIL" if bad[0] else "WARN" if bad[1] else "PASS"


def probe(d, nf, max_rows=400_000, seed=42):
    """Grouped-CV AUC of LightGBM trained on nuisance attributes only. Rows are weighted so that benign and
    attack weigh the same and every attack family weighs the same: otherwise the family with most flows (a scan,
    a MAC flood's forged frames) alone decides whether an attribute "predicts the label"."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(len(d), min(len(d), max_rows), replace=False))
    d, nf = d.iloc[take], nf.iloc[take]
    y = (d["family"] != "benign").to_numpy().astype(int)
    fam = d["family"].to_numpy()
    cnt = pd.Series(fam).map(pd.Series(fam).value_counts()).to_numpy()
    n_att = max(len(set(fam) - {"benign"}), 1)
    w = np.where(y == 1, 0.5 / (n_att * cnt), 0.5 / cnt) * len(y)
    # group by capture and source host, so a host's own flows never sit on both sides of a fold
    groups = (d["run"].astype(str) + "|" + d.get("IPV4_SRC_ADDR", pd.Series("", index=d.index)).astype(str)).to_numpy()
    n_splits = min(5, len(set(groups)))
    res = {}
    sets = {k: [k] for k in nf.columns}
    sets["ALL"] = list(nf.columns)
    fams = sorted(set(fam))
    for name, cols in sets.items():
        x = nf[cols].apply(lambda s: s.astype("category").cat.codes).to_numpy()
        # AUC within each held-out fold, then averaged: pooling out-of-fold scores across folds lets the
        # folds' different attack rates fake a signal for a feature that carries none (constant predictions)
        aucs, fam_aucs = [], []
        for tr, te in GroupKFold(n_splits).split(x, y, groups):
            if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
                continue
            m = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, random_state=seed, n_jobs=4)
            m.fit(x[tr], y[tr], sample_weight=w[tr], categorical_feature=list(range(x.shape[1])))
            aucs.append(roc_auc_score(y[te], m.predict_proba(x[te])[:, 1], sample_weight=w[te]))
            if len(set(fam[tr])) > 2:
                mf = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, random_state=seed, n_jobs=4)
                mf.fit(x[tr], fam[tr], sample_weight=w[tr], categorical_feature=list(range(x.shape[1])))
                pf = mf.predict_proba(x[te])
                # family X vs benign only: ports that tell one family's protocol from another's are not a
                # shortcut; context that tells family X from the benign traffic of the same kind is
                for c in fams:
                    if c == "benign" or c not in mf.classes_:
                        continue
                    sel = np.isin(fam[te], (c, "benign"))
                    yy = fam[te][sel] == c
                    if 0 < yy.sum() < len(yy):
                        fam_aucs.append((c, roc_auc_score(yy, pf[sel][:, list(mf.classes_).index(c)])))
        auc = float(np.mean(aucs)) if aucs else float("nan")
        by_fam = pd.DataFrame(fam_aucs, columns=["f", "auc"]).groupby("f")["auc"].mean() if fam_aucs else pd.Series()
        fauc = float(by_fam.mean()) if len(by_fam) else float("nan")
        strength = max([v for v in (auc, 1 - auc, fauc, 1 - fauc) if v == v] or [0])
        res[name] = {"auc_attack": round(auc, 4), "auc_family_macro": round(fauc, 4),
                     "folds": len(aucs), "auc_by_family": {k: round(float(v), 3) for k, v in by_fam.items()}, "strength": round(float(strength), 4), "in_text": IN_TEXT.get(name, "-"),
                     "grade": _grade(strength, AUC_FAIL, AUC_WARN)}
    return res


def twin_coverage(d, nf):
    """Per family: share of flows whose nuisance signature also appears in >= 1 benign flow."""
    key_cols = [k for k in TWIN_KEY if k in nf]
    key = nf[key_cols].agg("|".join, axis=1)
    benign = set(key[d["family"] == "benign"])
    out = {}
    for f in sorted(set(d["family"]) - {"benign"}):
        m = d["family"] == f
        cov = float(key[m].isin(benign).mean())
        out[f] = {"coverage": round(cov, 4), "n": int(m.sum()), "grade": _grade(cov, COV_FAIL, COV_WARN, False)}
    return {"key": key_cols, "families": out}


# ---- layer 3: counterfactual invariance -------------------------------------------------------------------

def counterfactual(d, attr, rng):
    """Copy of d with one nuisance attribute replaced by values drawn from the benign rows."""
    out = d.copy()
    ben = d[d["family"] == "benign"]
    pick = rng.integers(0, len(ben), len(d))
    if attr == "ttl":
        out["MIN_TTL"] = ben["MIN_TTL"].to_numpy()[pick]
        out["MAX_TTL"] = ben["MAX_TTL"].to_numpy()[pick]
    elif attr in ("dst_port", "src_port"):
        c = "L4_DST_PORT" if attr == "dst_port" else "L4_SRC_PORT"
        out[c] = ben[c].to_numpy()[pick]
    elif attr == "tcp_win":
        out["TCP_WIN_MAX_IN"] = ben["TCP_WIN_MAX_IN"].to_numpy()[pick]
    elif attr == "edr_seen":
        from edr_context import EDR_COLS
        cols = [c for c in EDR_COLS if c in d]
        out[cols] = ben[cols].to_numpy()[pick]
    else:
        raise ValueError(f"no counterfactual for {attr}")
    return out


def invariance(score_fn, d, attrs=("ttl", "dst_port", "src_port", "tcp_win", "edr_seen"), seed=42):
    """score_fn(frame) -> boolean flags (True = attack). Flip rate and per-family recall change per attribute."""
    rng = np.random.default_rng(seed)
    base = np.asarray(score_fn(d))
    res = {}
    for a in attrs:
        need = NUISANCE[a][0]
        if not all(c in d for c in need):
            continue
        cf = np.asarray(score_fn(counterfactual(d, a, rng)))
        flip = float((cf != base).mean())
        rec = {f: round(float(cf[d["family"].to_numpy() == f].mean() - base[d["family"].to_numpy() == f].mean()), 4)
               for f in sorted(set(d["family"]))}
        # edr_seen swaps the whole EDR block, i.e. the process behaviour the detector is meant to use: a high
        # flip rate there measures reliance on behaviour, not a shortcut, so it is reported but not graded
        grade = "info" if a == "edr_seen" else _grade(flip, FLIP_FAIL, FLIP_WARN)
        res[a] = {"flip_rate": round(flip, 4), "recall_delta": rec, "grade": grade}
    return res


# ---- layer 4: split protocols -----------------------------------------------------------------------------

def splits(d):
    """(name, train mask, test mask) for the generalisation protocols that the data supports."""
    out = []
    for f in sorted(set(d["family"]) - {"benign"}):
        out.append((f"leave-family-out:{f}", d["family"] != f, d["family"].isin([f, "benign"])))
    for s in sorted(set(d["Scenario"]) - {"benign"}):
        out.append((f"leave-scenario-out:{s}", d["Scenario"] != s, d["Scenario"].isin([s, "benign"])))
    if "sensor" in d and {"span", "erspan"} <= set(d["sensor"]):
        out.append(("cross-sensor:span->erspan", d["sensor"] == "span", d["sensor"] == "erspan"))
    z = zone(d["IPV4_SRC_ADDR"]) if "IPV4_SRC_ADDR" in d else None
    if z is not None and {"lan", "internet"} <= set(z):
        out.append(("cross-zone:lan->internet", (z == "lan").to_numpy(), (z == "internet").to_numpy()))
    for c in sorted(set(d["capture"])):
        out.append((f"leave-capture-out:{c}", d["capture"] != c, d["capture"] == c))
    return out


# ---- training-side mitigation -----------------------------------------------------------------------------

def nuisance_augment(d, share=0.5, attrs=("ttl", "src_port", "tcp_win"), seed=42):
    """For a random share of rows of every class, resample nuisance attributes from the pooled benign rows."""
    rng = np.random.default_rng(seed)
    out = d.copy()
    m = rng.random(len(d)) < share
    for a in attrs:
        if all(c in d for c in NUISANCE[a][0]):
            cf = counterfactual(d[m] if m.any() else d.iloc[:0], a, rng) if m.any() else None
            if cf is not None:
                cols = NUISANCE[a][0] if a != "edr_seen" else list(cf.columns)
                out.loc[m, cols] = cf[cols].to_numpy()
    return out


def group_balance(d, per_cell=2000, seed=42):
    """Equal sample per (family, src zone, sensor) cell, so no cell's context can stand in for its label."""
    keys = [d["family"], zone(d["IPV4_SRC_ADDR"]).to_numpy()]
    if "sensor" in d:
        keys.append(d["sensor"])
    g = pd.Series(list(zip(*keys)), index=d.index)
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(ix, min(per_cell, len(ix)), replace=False)
                          for ix in g.groupby(g).indices.values()])
    return d.iloc[np.sort(idx)]


def audit(caps):
    d = load(caps)
    nf = nuisance_frame(d)
    rep = {"captures": caps, "flows": int(len(d)),
           "families": d["family"].value_counts().to_dict(),
           "probe": probe(d, nf), "twin_coverage": twin_coverage(d, nf)}
    grades = [v["grade"] for v in rep["probe"].values()] + \
             [v["grade"] for v in rep["twin_coverage"]["families"].values()]
    rep["verdict"] = "FAIL" if "FAIL" in grades else "WARN" if "WARN" in grades else "PASS"
    out = f"{caps[0].rstrip('/')}/shortcut_audit.json"
    json.dump(rep, open(out, "w"), indent=1)
    print(f"verdict {rep['verdict']}  ({len(d)} flows, {out})")
    print("nuisance probe (label predicted from context only):")
    for k, v in rep["probe"].items():
        print(f"  {k:10s} AUC attack {v['auc_attack']:.3f}  family {v['auc_family_macro']}  "
              f"strength {v['strength']:.3f}  {v['grade']:4s}  in text: {v['in_text']}")
        hot = {f: a for f, a in v.get("auc_by_family", {}).items() if max(a, 1 - a) >= AUC_FAIL}
        if hot:
            print(f"  {'':10s} families >= {AUC_FAIL}: {hot}")
    print(f"benign-twin coverage on {rep['twin_coverage']['key']}:")
    for k, v in rep["twin_coverage"]["families"].items():
        print(f"  {k:20s} {v['coverage']:.3f}  (n={v['n']})  {v['grade']}")
    return rep


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "audit":
        sys.exit(__doc__)
    audit(sys.argv[2:])
