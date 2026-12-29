"""
bert_eval.py -- BERT flow classifier (supervised local adaptation), same protocol as LightGBM:
train on capture A's labelled flows, test on capture B.

Each flow becomes a short text of its NetFlow fields, e.g.
  "proto 6 dport 22 in pkts 12 out pkts 10 in bytes 1500 ... server flags 27 ttl 64 64 ..."
and a small pre-trained BERT (google/bert_uncased_L-4_H-256_A-4, ~11M params) is fine-tuned to
predict benign vs each ATT&CK test. Classes are balanced by sampling up to PER_CLASS training flows
per class from capture A. Reported like LightGBM: per-technique detection (predicted as any
attack), share typed as the right technique, benign false-alarm rate, macro F1.

Usage: python3 bert_eval.py capA capB out_prefix
"""

import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "google/bert_uncased_L-4_H-256_A-4"
PER_CLASS, EPOCHS, BATCH, LR, MAXLEN, SEED = 4000, 3, 64, 5e-5, 128, 42
FIELDS = [("PROTOCOL", "proto"), ("L4_DST_PORT", "dport"), ("IN_PKTS", "in pkts"), ("OUT_PKTS", "out pkts"),
          ("IN_BYTES", "in bytes"), ("OUT_BYTES", "out bytes"), ("TCP_FLAGS", "flags"),
          ("CLIENT_TCP_FLAGS", "client flags"), ("SERVER_TCP_FLAGS", "server flags"),
          ("MIN_TTL", "ttl min"), ("MAX_TTL", "ttl max"), ("LONGEST_FLOW_PKT", "longest"),
          ("SHORTEST_FLOW_PKT", "shortest"), ("RETRANSMITTED_IN_PKTS", "retx in"),
          ("RETRANSMITTED_OUT_PKTS", "retx out"), ("NUM_PKTS_UP_TO_128_BYTES", "small pkts"),
          ("NUM_PKTS_1024_TO_1514_BYTES", "large pkts"), ("TCP_WIN_MAX_IN", "win in"),
          ("TCP_WIN_MAX_OUT", "win out"), ("ICMP_TYPE", "icmp"), ("DNS_QUERY_TYPE", "dns type"),
          ("FTP_COMMAND_RET_CODE", "ftp code")]


def to_text(df):
    cols = [df[c].astype(np.int64).astype(str) for c, _ in FIELDS]
    out = pd.Series([""] * len(df), index=df.index)
    for (c, name), v in zip(FIELDS, cols):
        out = out + name + " " + v + " "
    return out.str.strip().tolist()


def main(a_dir, b_dir, out_prefix):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = pd.concat([pd.read_csv(f"{d}/lab_flows.csv") for d in a_dir.split(",")], ignore_index=True)  # e.g. "capA,capA2"
    te = pd.read_csv(f"{b_dir}/lab_flows.csv")
    classes = sorted(set(tr["Scenario"]))
    cidx = {c: i for i, c in enumerate(classes)}
    idx = np.concatenate([rng.choice(np.flatnonzero(tr["Scenario"].values == c),
                                     min(PER_CLASS, int((tr["Scenario"] == c).sum())), replace=False) for c in classes])
    rng.shuffle(idx)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(classes)).to(device)
    xtr, ytr = to_text(tr.iloc[idx]), torch.tensor(tr["Scenario"].iloc[idx].map(cidx).values)
    print(f"training on {len(idx):,} capture-A flows ({len(classes)} classes, <= {PER_CLASS}/class), "
          f"{sum(p.numel() for p in model.parameters()):,} params | example: {xtr[0]}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for s in range(0, len(xtr), BATCH):
            b = perm[s:s + BATCH]
            enc = tok([xtr[i] for i in b], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
            loss = model(**enc, labels=ytr[b].to(device)).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        print(f"  epoch {ep + 1}/{EPOCHS} loss {tot / len(xtr):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    xte, preds = to_text(te), []
    with torch.no_grad():
        for s in range(0, len(xte), 512):
            enc = tok(xte[s:s + 512], padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt").to(device)
            preds.append(model(**enc).logits.argmax(1).cpu().numpy())
    pred = np.array(classes)[np.concatenate(preds)]
    scen = te["Scenario"].values
    ben = scen == "benign"
    rep = {}
    print(f"\ncapture B: {len(scen):,} flows")
    print(f"{'technique':<24} {'flows':>7} | {'BERT det':>8} {'BERT right type':>15}")
    for t in [c for c in pd.unique(scen) if c != "benign"]:
        m = scen == t
        rep[t] = {"flows": int(m.sum()), "bert_dr": float((pred[m] != "benign").mean() * 100),
                  "bert_type": float((pred[m] == t).mean() * 100)}
        print(f"{t:<24} {m.sum():>7,} | {rep[t]['bert_dr']:>7.1f}% {rep[t]['bert_type']:>14.1f}%")
    far = float((pred[ben] != "benign").mean() * 100)
    mf1 = f1_score(scen, pred, labels=sorted(set(scen)), average="macro", zero_division=0) * 100
    print(f"{'benign false alarms':<24} {ben.sum():>7,} | {far:>7.2f}%")
    print(f"BERT per-technique macro F1 on capture B: {mf1:.2f}%")
    json.dump({"per_technique": rep, "benign_far": far, "macro_f1": mf1}, open(f"{out_prefix}_report.json", "w"), indent=2)


if __name__ == "__main__":
    main(*sys.argv[1:4])
