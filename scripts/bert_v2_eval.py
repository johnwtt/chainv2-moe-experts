"""
bert_v2_eval.py -- better flow-to-text for the BERT detector, tested on unseen techniques.

Same protocol as bert_eval.py (train on round-2 captures, test on round-4 capture D), with the
flow-to-text representation as the only variable:

  v1  the original 22-field text, raw numbers (bert_eval.py baseline)
  v2  all 33 raw NetFlow columns LightGBM uses
  v3  v2 with every number written as a log2 bin token ("out bytes b9"), so magnitudes are
      comparable tokens instead of arbitrary word pieces
  v4  v3 plus host-context words computed from the source's own recent traffic (last 10 s):
      flows from the source, flows to the same dst:port, distinct dst ports. Causal (past only).

Reported for every technique: detection (predicted as any attack); false alarms on genuinely
benign hosts (flows that touch no attacker IP). Labels are used only to train on the training
captures and to score the test capture.

v4 is the DEFAULT BERT detector (best on unseen techniques and the only BERT that sees the Caldera
C2 channel); the other variants are kept for comparison.

Usage: python3 bert_v2_eval.py capA,capA2 capD out_prefix [variants, default v4; e.g. v1,v2,v3,v4]
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import bert_eval as B
from flow_context import CTX_COLS, CTX_WINDOW, add_context  # noqa: F401 (re-exported)
import eval_round2 as E

MODEL, PER_CLASS, EPOCHS, BATCH, LR, MAXLEN, SEED = B.MODEL, 4000, 3, 64, 5e-5, 288, 42
SEED = int(os.environ.get("BERT_SEED", SEED))   # env override, for repeated runs with other seeds
# env BERT_DROP=f1,f2: fields left out of the text when training and predicting (default none)
DROP = tuple(f for f in os.environ.get("BERT_DROP", "").split(",") if f)
# env BERT_PERTURB=p: in training, a share p of the sampled attack flows is replaced by a random sendable variant
# (perturb(): what an evading attacker can change, made feasible by feasibility.project); default 0 = off
PERTURB = float(os.environ.get("BERT_PERTURB", 0))
# env BERT_EDR=1: append the behavioural EDR context of edr_context.py (edr_* columns of lab_flows.csv) to the
# text; flows without those columns or without a matched connect() read "edr seen 0". Default off.
EDR = os.environ.get("BERT_EDR", "") == "1"
ATTACKERS = {"172.30.0.101", "172.30.0.102", "172.30.0.103"}


def name_of(col):
    return col.lower().replace("_", " ")


CTX_VARIANTS = ("v4", "v4np")   # variants whose text includes the add_context() counts
EPHEMERAL = 32768               # Linux ip_local_port_range start; the random lab service ports stay below it


def to_text(df, variant, ctx=None, drop=()):
    """drop: field names left out of the text (ShortcutCatcher-style ablation); default none.
    v4np: v4 with both port numbers replaced by "svc" (< EPHEMERAL) or "eph", so the text never
    names a port and a model cannot key on the lab's service port numbers."""
    if variant == "v1":
        return B.to_text(df)
    cols = list(E.FEATURES)
    vals = df[cols].astype(np.int64)
    if ctx is not None:
        cols = cols + list(ctx.columns)
        vals = pd.concat([vals, ctx.astype(np.int64)], axis=1)
    keep_raw = {"PROTOCOL", "L4_DST_PORT", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
                "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE", "MIN_TTL", "MAX_TTL"}
    parts = []
    for c in cols:
        if c in drop:
            continue
        v = vals[c].clip(lower=0)
        if variant == "v4np" and c in ("L4_SRC_PORT", "L4_DST_PORT"):   # no port numbers: service side vs ephemeral
            tok = pd.Series(np.where(v >= EPHEMERAL, "eph", "svc"), index=v.index)
        elif variant in ("v3", "v4", "v4np") and c not in keep_raw:   # categorical-ish fields stay as exact values
            tok = "b" + np.floor(np.log2(v + 1)).astype(np.int64).astype(str)
        else:
            tok = v.astype(str)
        parts.append(name_of(c) + " " + tok)
    if EDR:
        parts.insert(0, edr_text(df, drop))
    out = parts[0]
    for p in parts[1:]:
        out = out + " " + p
    return out.tolist()


def edr_text(df, drop=()):
    """Behaviour words first so MAXLEN cannot truncate EDR; honor per-field ablation."""
    from edr_context import EDR_COLS
    e = df.reindex(columns=EDR_COLS).fillna(-1).astype(np.int64)
    seen = e["edr_seen"].eq(1)
    words = pd.Series("", index=df.index)
    for c in EDR_COLS:
        if c in drop:
            continue
        if c == "edr_seen":
            token = seen.astype(int).astype(str)
        elif c == "edr_anc_out":
            token = e[c].clip(lower=0).astype(str)
        else:
            token = "b" + np.floor(np.log2(e[c].clip(lower=0) + 1)).astype(np.int64).astype(str)
        if c != "edr_seen":
            token = token.where(seen & e[c].ge(0), "na")
        words = words + " " + name_of(c) + " " + token
    return words.str.strip()


def perturb_edr(df, rng):
    """EDR robustness augmentation: hide observations or thin historical counts.

    A stress test for telemetry loss, not a claim that an attacker controls EDR.
    Uses no labels, names, endpoints, paths, or command lines.
    """
    from edr_context import EDR_COLS
    out = df.reindex(columns=EDR_COLS).fillna(-1).astype(np.int64).copy()
    hide = rng.random(len(out)) < 0.2
    for c in EDR_COLS[2:]:
        vals = out[c].to_numpy()
        out[c] = np.where(vals < 0, -1, np.floor(vals / rng.uniform(1,3,len(out)))).astype(np.int64)
    out.loc[hide, EDR_COLS] = [0,-1,-1,-1,-1,-1]
    return out


def perturb(df, ctx, rng):
    """A random sendable variant of each (attack) flow: what an evading attacker controls, drawn at random --
    source port, TCP window, DNS query id, TTL, up to 2x its own packets (40-1514 bytes each), and sending up
    to 3x slower (host-context counts / U(1,3)) -- then made feasible by feasibility.project(max_slowdown=3).
    Returns (features, context) frames for df's rows."""
    import feasibility as F
    feats = list(E.FEATURES)
    cols = feats + list(ctx.columns)
    idx = {c: i for i, c in enumerate(cols)}
    orig = np.concatenate([df[feats].to_numpy(np.float64), ctx.to_numpy(np.float64)], 1)
    x, n = orig.copy(), len(orig)
    x[:, idx["L4_SRC_PORT"]] = rng.integers(1024, 65536, n)
    x[:, idx["TCP_WIN_MAX_IN"]] = rng.integers(1, 65536, n)
    x[:, idx["DNS_QUERY_ID"]] = rng.integers(0, 65536, n)
    ttl = rng.integers(1, 256, n)
    x[:, idx["MIN_TTL"]] = ttl
    x[:, idx["MAX_TTL"]] = ttl + np.clip(orig[:, idx["MAX_TTL"]] - orig[:, idx["MIN_TTL"]], 0, None)
    add = np.floor(orig[:, idx["IN_PKTS"]] * rng.uniform(0, 1, n))
    x[:, idx["IN_PKTS"]] += add
    x[:, idx["IN_BYTES"]] += add * rng.integers(40, 1515, n)
    for c in ctx.columns:
        x[:, idx[c]] = orig[:, idx[c]] / rng.uniform(1, 3, n)
    x = F.project(x, orig, idx, max_slowdown=3).astype(np.int64)
    return (pd.DataFrame(x[:, :len(feats)], columns=feats, index=df.index),
            pd.DataFrame(x[:, len(feats):], columns=ctx.columns, index=ctx.index))


def train_variant(variant, tr, ctx_tr, device):
    """Train the BERT detector for one flow-to-text variant; returns (model, tokenizer, classes)."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    classes = sorted(set(tr["Scenario"]))
    cidx = {c: i for i, c in enumerate(classes)}
    idx = np.concatenate([rng.choice(np.flatnonzero(tr["Scenario"].values == c),
                                     min(PER_CLASS, int((tr["Scenario"] == c).sum())), replace=False) for c in classes])
    rng.shuffle(idx)
    use_ctx = variant in CTX_VARIANTS
    sel, csel = tr.iloc[idx], ctx_tr.iloc[idx] if use_ctx else None
    if PERTURB:
        if not use_ctx:
            sys.exit("BERT_PERTURB needs a context variant (v4 / v4np)")
        prng = np.random.default_rng(SEED + 1)    # own stream: the flow sample stays the same as without it
        m = (sel["Scenario"].to_numpy() != "benign") & (prng.random(len(sel)) < PERTURB)
        f, c = perturb(sel[m], csel[m], prng)
        sel, csel = sel.copy(), csel.copy()
        sel.loc[sel.index[m], list(E.FEATURES)] = f.to_numpy()
        csel.loc[csel.index[m], list(csel.columns)] = c.to_numpy()
        if EDR:
            from edr_context import EDR_COLS
            sel.loc[sel.index[m], EDR_COLS] = perturb_edr(sel.loc[sel.index[m]], prng).to_numpy()
    xtr = to_text(sel, variant, csel, DROP)
    ytr = torch.tensor(tr["Scenario"].iloc[idx].map(cidx).values)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr))
        for s in range(0, len(xtr), BATCH):
            b = perm[s:s + BATCH]
            enc = tok([xtr[i] for i in b], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
            loss = model(**enc, labels=ytr[b].to(device)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), tok, classes


@torch.no_grad()
def predict_proba(model, tok, variant, df, ctx, device):
    """Class probabilities for each flow (ctx: add_context() output, used by v4 only)."""
    xs, out = to_text(df, variant, ctx if variant in CTX_VARIANTS else None, DROP), []
    for s in range(0, len(xs), 512):
        enc = tok(xs[s:s + 512], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
        out.append(torch.softmax(model(**enc).logits, 1).cpu().numpy())
    return np.concatenate(out)


def run_variant(variant, tr, te, ctx_tr, ctx_te, device):
    t0 = time.time()
    model, tok, classes = train_variant(variant, tr, ctx_tr, device)
    t_train = time.time() - t0
    pred = np.array(classes)[predict_proba(model, tok, variant, te, ctx_te, device).argmax(1)]
    xte = to_text(te.iloc[:200], variant, ctx_te.iloc[:200] if variant in CTX_VARIANTS else None)
    n_tok = int(np.mean([len(tok(t)["input_ids"]) for t in xte]))
    print(f"  {variant}: trained in {t_train:.0f}s | ~{n_tok} tokens/flow | e.g. {xte[0][:150]}...")
    return pred


def main(train_dirs, test_dir, out_prefix, variants="v4"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = pd.concat([pd.read_csv(f"{d}/lab_flows.csv") for d in train_dirs.split(",")], ignore_index=True)
    te = pd.read_csv(f"{test_dir}/lab_flows.csv")
    ctx_tr = pd.concat([add_context(pd.read_csv(f"{d}/lab_flows.csv")) for d in train_dirs.split(",")], ignore_index=True)
    ctx_te = add_context(te)
    scen = te["Scenario"].values
    true_benign = (scen == "benign") & ~(te["IPV4_SRC_ADDR"].isin(ATTACKERS) | te["IPV4_DST_ADDR"].isin(ATTACKERS)).values
    preds = {v: run_variant(v, tr, te, ctx_tr, ctx_te, device) for v in variants.split(",")}
    if "v1" in preds and "v4" in preds:   # ensemble: alert if either representation flags the flow
        preds["v1|v4"] = np.where(preds["v1"] != "benign", preds["v1"], preds["v4"])
    for v, p in preds.items():
        np.save(f"{out_prefix}_pred_{v.replace('|', '_or_')}.npy", p)
    techs = [c for c in pd.unique(scen) if c != "benign"]
    print(f"\n{'technique':<24} {'flows':>6} " + " ".join(f"{v:>7}" for v in preds))
    rep = {}
    for t in techs:
        m = scen == t
        rep[t] = {v: float((p[m] != "benign").mean() * 100) for v, p in preds.items()}
        print(f"{t:<24} {m.sum():>6,} " + " ".join(f"{rep[t][v]:>6.1f}%" for v in preds))
    far = {v: float((p[true_benign] != "benign").mean() * 100) for v, p in preds.items()}
    det = {v: sum(rep[t][v] >= 90 for t in techs) for v in preds}
    print(f"{'false alarms (benign hosts)':<31} " + " ".join(f"{far[v]:>6.2f}%" for v in preds))
    print(f"{'techniques detected >= 90%':<31} " + " ".join(f"{det[v]:>4}/{len(techs)}" for v in preds))
    json.dump({"detection": rep, "benign_far": far, "detected_ge90": det}, open(f"{out_prefix}_report.json", "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:])
