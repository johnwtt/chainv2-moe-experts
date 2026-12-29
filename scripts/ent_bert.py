"""
ent_bert.py -- behavioural BERT detector + family classifier on the enterprise lab (ENT_LAB.md), with the
shortcut-mitigation protocol of shortcut_guard.py.

Text per flow (identity-free): EDR outbound tree words (bert_v2_eval.edr_text) + inbound/lateral words
(edr_lateral.LAT_COLS) + the v4np flow text (log2-binned NetFlow, ports only as svc/eph, causal host context from
edr_experiment.causal_context). Labels are attack families (scenarios.csv "family"), so the model both finds
(attack score = 1 - P(benign)) and classifies (argmax over attack families).

Mitigation (--mitigate): TCP window fields left out of the text (shortcut_guard tcp_win WARN, a scanner
fingerprint); nuisance_augment resamples TTL and source port from benign for half of the rows; group_balance
samples equal (family, source zone, sensor) cells instead of a per-class cap.

Protocol, no test-set tuning: the alarm threshold is set at FAR 1% on held-out training benign (20% of the
training source hosts, grouped by run|src IP so a host never sits on both sides); the test captures are only
scored. Reported: per-family recall, benign FAR, family confusion of detected flows, counterfactual invariance
(shortcut_guard.invariance on TTL, ports, TCP window, EDR coverage), and with --leave-family-out each family's
recall when it was absent from training (counted as detected if flagged as any attack).

With --long the text also carries long-horizon host context (long_text). --edr-dropout p blanks the EDR and
lateral columns of a share p of the training rows (edr_dropout): run A+B (agent before l2d) -> C (agent l2d)
showed the long model collapsing when the agent's event coverage changed (EDR-block flip rate 0.34).

Usage: python3 ent_bert.py OUT --train ent/entA/span [...] --test ent/entB/span ent/entB/erspan
                            [--mitigate] [--long] [--edr-dropout 0.3] [--seed 42] [--leave-family-out]
"""

import argparse
import json
import os

os.environ.setdefault("BERT_EDR", "1")   # bert_v2_eval reads it at import: EDR words go first in the text

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

import bert_v2_eval as V  # noqa: E402
import shortcut_guard as G  # noqa: E402
from edr_experiment import causal_context, gpu_guard  # noqa: E402
from edr_lateral import LAT_COLS  # noqa: E402
from flow_context import CTX_LONG_COLS, add_context_long  # noqa: E402

FAR, HOLDOUT, PER_CLASS = 0.01, 0.2, 4000
MAXLEN = 336   # EDR + lateral words in front make ~295 tokens; bert_v2_eval's 288 would cut the ctx_* words at the end
LONG = False   # --long: long-horizon host context words (slow brute force, beacons), MAXLEN raised to 384
TCP_WIN = ("TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT")


def lat_text(df):
    """Inbound/lateral behaviour words (edr_lateral.py); "na" when the flow matched no accept()/connect()."""
    e = df.reindex(columns=LAT_COLS).fillna(-1).astype(np.int64)
    words = "lat in " + e["edr_in_seen"].clip(lower=0).astype(str)
    for c, name in (("edr_in_spawn", "spawn"), ("edr_in_fanin", "fanin")):
        tok = ("b" + np.floor(np.log2(e[c].clip(lower=0) + 1)).astype(np.int64).astype(str)).where(e[c] >= 0, "na")
        words = words + f" {name} " + tok
    return words + " remote " + e["edr_rem_anc"].astype(str).where(e["edr_rem_anc"] >= 0, "na")


def long_text(df):
    """Long-horizon host context (flow_context.add_context_long, causal): flows of the source in 60 s / 600 s,
    to the same service in 600 s / 3600 s, distinct destinations in 600 s, and regularity of the gaps to that
    service (beacon: low; "na" with fewer than 3 gaps)."""
    words = pd.Series("long", index=df.index)
    for c, name in (("ctx60_flows", "f60"), ("ctx600_flows", "f600"), ("ctx600_same_svc", "svc600"),
                    ("ctx3600_same_svc", "svc3600"), ("ctx600_dst_hosts", "hosts600")):
        words = words + f" {name} b" + np.floor(np.log2(df[c].clip(lower=0) + 1)).astype(np.int64).astype(str)
    cv = df["ctx_svc_gap_cv"]
    return words + " gapcv " + ("b" + np.floor(np.log2(cv.clip(lower=0) + 1)).astype(np.int64).astype(str)).where(cv < 999, "na")


def texts(df, drop):
    ctx = df[V.CTX_COLS] if all(c in df for c in V.CTX_COLS) else None
    flow = pd.Series(V.to_text(df, "v4np", ctx, drop), index=df.index)
    head = lat_text(df) + " " + long_text(df) if LONG else lat_text(df)
    return (head + " " + flow).tolist()


def load(caps):
    d = G.load(caps)
    for c in d["capture"].unique():   # host context per capture, causal (past flows of the same source only)
        m = d["capture"] == c
        d.loc[m, V.CTX_COLS] = causal_context(d[m]).to_numpy()
        if LONG:
            d.loc[m, CTX_LONG_COLS] = add_context_long(d[m])[CTX_LONG_COLS].to_numpy()
    return d


def sample(d, mitigate, rng):
    if mitigate:
        return G.group_balance(d, per_cell=PER_CLASS // 2, seed=int(rng.integers(1 << 30)))
    idx = np.concatenate([rng.choice(ix, min(PER_CLASS, len(ix)), replace=False)
                          for ix in d.groupby("family").indices.values()])
    return d.iloc[np.sort(idx)]


def edr_dropout(d, share, seed):
    """For a random share of rows, the EDR and lateral columns are set to "no event matched" (edr_seen 0, the
    rest -1): the model must still work where the agent saw nothing (agent gaps, a new agent version whose
    event coverage differs, hosts without an agent) instead of resting its decision on the EDR words alone."""
    from edr_context import EDR_COLS
    out = d.copy()
    m = np.random.default_rng(seed).random(len(d)) < share
    cols = [c for c in EDR_COLS + LAT_COLS if c in out]
    out.loc[m, cols] = -1
    if "edr_seen" in out:
        out.loc[m, "edr_seen"] = 0
    if "edr_in_seen" in out:
        out.loc[m, "edr_in_seen"] = 0
    return out


def train(d, classes, drop, seed, device):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(V.MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(V.MODEL, num_labels=len(classes)).to(device)
    x, y = texts(d, drop), torch.tensor(d["family"].map({c: i for i, c in enumerate(classes)}).to_numpy())
    opt = torch.optim.AdamW(model.parameters(), lr=V.LR)
    for _ in range(V.EPOCHS):
        model.train()
        perm = torch.randperm(len(x))
        for s in range(0, len(x), V.BATCH):
            b = perm[s:s + V.BATCH]
            enc = tok([x[i] for i in b], padding=True, truncation=True, max_length=MAXLEN,
                      return_tensors="pt").to(device)
            loss = model(**enc, labels=y[b].to(device)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), tok


@torch.no_grad()
def proba(model, tok, d, drop, device):
    """Class probabilities; model may be a list (seed ensemble: mean of the members' probabilities)."""
    if isinstance(model, list):
        return np.mean([proba(m, tok, d, drop, device) for m in model], axis=0)
    x, out = texts(d, drop), []
    for s in range(0, len(x), 512):
        enc = tok(x[s:s + 512], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits.float(), 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def holdout_split(d, seed):
    """Hold out HOLDOUT of the training source hosts (run|src IP groups) for threshold calibration."""
    g = d["run"].astype(str) + "|" + d["IPV4_SRC_ADDR"].astype(str)
    hosts = g.unique()
    rng = np.random.default_rng(seed)
    held = set(rng.choice(hosts, max(1, int(len(hosts) * HOLDOUT)), replace=False))
    m = g.isin(held).to_numpy()
    return d[~m], d[m]


def evaluate(name, model, tok, classes, thr, test, drop, device):
    p = proba(model, tok, test, drop, device)
    ib = classes.index("benign")
    score = 1 - p[:, ib]
    flag = score >= thr
    att = p.copy()
    att[:, ib] = -1
    pred_fam = np.array(classes)[att.argmax(1)]
    fam = test["family"].to_numpy()
    rep = {"set": name, "n": int(len(test)), "far": round(float(flag[fam == "benign"].mean()), 4), "recall": {},
           "confusion": {}}
    for f in sorted(set(fam) - {"benign"}):
        m = fam == f
        rep["recall"][f] = {"n": int(m.sum()), "recall": round(float(flag[m].mean()), 4)}
        hit = m & flag
        rep["confusion"][f] = pd.Series(pred_fam[hit]).value_counts().to_dict()
    scen = test["Scenario"].to_numpy()
    rep["recall_by_scenario"] = {s: round(float(flag[scen == s].mean()), 4) for s in sorted(set(scen) - {"benign"})}

    def score_fn(frame):
        return 1 - proba(model, tok, frame, drop, device)[:, ib] >= thr
    rep["invariance"] = G.invariance(score_fn, test)
    return rep


def run(args, train_d, tests, classes, tag, device):
    rng = np.random.default_rng(args.seed)
    drop = TCP_WIN if args.mitigate else ()
    fit, cal = holdout_split(train_d, args.seed)
    fit = sample(fit, args.mitigate, rng)
    if args.mitigate:
        fit = G.nuisance_augment(fit, share=0.5, attrs=("ttl", "src_port"), seed=args.seed)
    if args.edr_dropout:
        fit = edr_dropout(fit, args.edr_dropout, args.seed + 7)
    model = []
    for k in range(args.ensemble):   # members differ in init/order only; same fit set, same calibration hosts
        m, tok = train(fit, classes, drop, args.seed + 1000 * k, device)
        model.append(m)
    cb = cal[cal["family"] == "benign"]
    thr = float(np.quantile(1 - proba(model, tok, cb, drop, device)[:, classes.index("benign")], 1 - args.far))
    out = {"tag": tag, "train_rows": int(len(fit)), "cal_benign": int(len(cb)), "threshold": thr, "far_target": args.far,
           "results": [evaluate(n, model, tok, classes, thr, t, drop, device) for n, t in tests]}
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--mitigate", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--leave-family-out", action="store_true")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--edr-dropout", type=float, default=0.0)
    ap.add_argument("--far", type=float, default=FAR, help="FAR target for the threshold on held-out training benign")
    ap.add_argument("--ensemble", type=int, default=1, help="average N models trained with seeds seed+1000k")
    args = ap.parse_args()
    global LONG, MAXLEN
    if args.long:
        LONG, MAXLEN = True, 384
    gpu_guard()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load(args.train)
    tests = [(c, load([c])) for c in args.test]
    classes = sorted(set(tr["family"]))
    tag = f"v4np_edr_lat{'_long' if args.long else ''}{'_mit' if args.mitigate else ''}{f'_edrdrop{args.edr_dropout:g}' if args.edr_dropout else ''}{f'_ens{args.ensemble}' if args.ensemble > 1 else ''}{f'_far{args.far:g}' if args.far != FAR else ''}_s{args.seed}"
    res = {"args": vars(args), "classes": classes, "runs": [run(args, tr, tests, classes, tag, device)]}
    if args.leave_family_out:
        for f in [c for c in classes if c != "benign"]:
            sub = tr[tr["family"] != f]
            cls = sorted(set(sub["family"]))
            tt = [(n, t[t["family"].isin([f, "benign"])]) for n, t in tests]
            res["runs"].append(run(args, sub, tt, cls, f"{tag}_without_{f}", device))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for r in res["runs"]:
        for e in r["results"]:
            rec = {f: v["recall"] for f, v in e["recall"].items()}
            inv = {a: v["flip_rate"] for a, v in e["invariance"].items()}
            print(f"{r['tag']} | {e['set']} | FAR {e['far']:.4f} | recall {rec} | flips {inv}", flush=True)


if __name__ == "__main__":
    main()
