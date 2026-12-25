"""
ent_moe_true.py -- true soft Mixture-of-Experts detector with MITRE-tactic experts.

Design: ent_moe_design.md (approved 2026-12-08). Replaces the hard-gate spike (ent_moe.py, kept for reference).

Architecture: a shared mini-BERT encoder (bert_v2_eval.MODEL, same as ent_bert) produces h = CLS(last_hidden).
A learned gating net g = softmax(W_g h) mixes K=5 MITRE-tactic experts; each expert is a small MLP head over
ALL C family classes. Mixed logits z = sum_k g_k * z_k -> one softmax -> attack score = 1 - P(benign), with a
SINGLE threshold calibrated to FAR on held-out training benign (grouped by run|src IP). This is a true soft MoE
(learned gate x experts, mixed, one calibration point), not a hard router.

Three losses, end-to-end:
  1. CE(mixed_logits, family)                                   -- classification
  2. lambda1 * CE(gate_logits, tactic_expert(family))           -- gate supervision (attack rows only;
                                                                   benign = ignore_index, gate free)
  3. lambda2 * CV(importance)^2                                 -- load balance (Shazeer), stops gate collapse

Reuses ent_bert's FROZEN text/data pipeline UNCHANGED (import only): texts, load, sample, holdout_split, TCP_WIN,
and -- with --mitigate -- shortcut_guard.group_balance + nuisance_augment, mirroring ent_bert.run. JA3/JA4 is NOT
fed to the model (ja3_audit: JA3-only recall ~0.014, leave-tool-out ~0 -> tool-fingerprint shortcut). The model
input text is identical to ent_bert's.

HARD DEPENDENCY: train benign must include benign TLS (benignTLS1 as a TRAIN capture); entTLS1 stays TEST. Without
it the FAR reproduces the single-BERT / spike failure (root cause = training-data TLS gap, not architecture).

Usage (on 10.0.12.30, from ~/idslab, IDSLAB_CH_PASSWORD set, GPU free -- gpu_guard enforces >8GB/low-free):
  python3 ent_moe_true.py ent/results/entTLS1_moeTrue.json \
      --train ent/benignTLS1/span ent/benignTLS1/erspan ent/entA/span [...] \
      --test ent/entTLS1/span ent/entTLS1/erspan [--mitigate] [--seed 42]
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import shortcut_guard as G
from edr_experiment import gpu_guard

# K = 5 MITRE-tactic experts. tool_transfer + lateral_movement share one (both T1105 file transfer, push/pull).
EXPERTS = ("recon_scan", "brute_force", "exfiltration", "transfer_lateral", "c2_beacon")
EXPERT_OF_FAMILY = {
    "recon_scan": 0, "brute_force": 1, "exfiltration": 2,
    "tool_transfer": 3, "lateral_movement": 3, "c2_tasking_beacon": 4,
}
LAMBDA_GATE, LAMBDA_LB = 0.3, 0.05


class MoE(nn.Module):
    def __init__(self, model_name, n_classes, n_experts=len(EXPERTS), h_e=128):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_name)
        h = self.enc.config.hidden_size
        self.gate = nn.Linear(h, n_experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(h, h_e), nn.GELU(), nn.Linear(h_e, n_classes)) for _ in range(n_experts))

    def forward(self, **enc):
        h = self.enc(**enc).last_hidden_state[:, 0]          # [B, H] -- CLS
        gate_logits = self.gate(h)                           # [B, K]
        g = torch.softmax(gate_logits, -1)                   # [B, K]
        z = torch.stack([e(h) for e in self.experts], 1)     # [B, K, C]
        logits = (g.unsqueeze(-1) * z).sum(1)                # [B, C]
        return logits, gate_logits, g


def expert_target(fam):
    """Per-row expert id for attack rows; -1 (ignore) for benign and any unmapped label."""
    return torch.tensor([EXPERT_OF_FAMILY.get(f, -1) for f in fam], dtype=torch.long)


def train(d, classes, drop, seed, device):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(V.MODEL)
    model = MoE(V.MODEL, len(classes)).to(device)
    x = B.texts(d, drop)
    fam = d["family"].to_numpy()
    y = torch.tensor(np.array([classes.index(f) for f in fam]))
    gt = expert_target(fam)
    opt = torch.optim.AdamW(model.parameters(), lr=V.LR)
    for _ in range(V.EPOCHS):
        model.train()
        perm = torch.randperm(len(x))
        for s in range(0, len(x), V.BATCH):
            b = perm[s:s + V.BATCH]
            enc = tok([x[i] for i in b], padding=True, truncation=True, max_length=B.MAXLEN,
                      return_tensors="pt").to(device)
            logits, gate_logits, g = model(**enc)
            ce = F.cross_entropy(logits, y[b].to(device))
            gate_ce = F.cross_entropy(gate_logits, gt[b].to(device), ignore_index=-1)
            if torch.isnan(gate_ce):                         # a batch of all-benign rows -> no gate target
                gate_ce = torch.zeros((), device=device)
            imp = g.sum(0)                                   # importance per expert over the batch
            lb = (imp.std() / (imp.mean() + 1e-9)) ** 2      # CV(importance)^2
            loss = ce + LAMBDA_GATE * gate_ce + LAMBDA_LB * lb
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval(), tok


@torch.no_grad()
def proba(model, tok, d, drop, device, with_gate=False):
    x, out, gates = B.texts(d, drop), [], []
    for s in range(0, len(x), 512):
        enc = tok(x[s:s + 512], padding=True, truncation=True, max_length=B.MAXLEN, return_tensors="pt").to(device)
        logits, _, g = model(**enc)
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
        if with_gate:
            gates.append(g.float().cpu().numpy())
    p = np.concatenate(out) if out else np.zeros((0, len(model.experts[0][-1].bias)))
    return (p, np.concatenate(gates) if gates else np.zeros((0, len(EXPERTS)))) if with_gate else p


def macro_f1(y_true, y_pred, classes):
    f1s = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(float(np.mean(f1s)), 4)


def evaluate(name, model, tok, classes, thr, test, drop, device):
    p, gate = proba(model, tok, test, drop, device, with_gate=True)
    ib = classes.index("benign")
    score = 1 - p[:, ib]
    flag = score >= thr
    att = p.copy()
    att[:, ib] = -1
    pred_fam = np.array(classes)[att.argmax(1)]
    fam = test["family"].to_numpy()
    is_benign = fam == "benign"
    rep = {"set": name, "n": int(len(test)), "far": round(float(flag[is_benign].mean()), 4), "recall": {}}
    for f in sorted(set(fam) - {"benign"}):
        m = fam == f
        rep["recall"][f] = {"n": int(m.sum()), "recall": round(float(flag[m].mean()), 4)}
    rep["mean_recall"] = round(float(np.mean([v["recall"] for v in rep["recall"].values()])), 4) if rep["recall"] else 0.0
    # macro-F1 over the family argmax (benign included), and detection binary-F1 (attack vs benign)
    rep["macro_f1"] = macro_f1(fam, np.where(flag, pred_fam, "benign"), classes)
    tp = int((flag & ~is_benign).sum()); fp = int((flag & is_benign).sum()); fn = int((~flag & ~is_benign).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    rep["binary_f1"] = {"precision": round(prec, 4), "recall": round(rec, 4),
                        "f1": round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4)}
    # SHORTCUT-LEARNING CHECK: counterfactual flip rate per nuisance attribute (TTL, src/dst port, TCP window,
    # EDR coverage). High flip = the decision rides that shortcut, not attack behaviour. Mirrors ent_bert.evaluate.
    def score_fn(frame):
        return (1 - proba(model, tok, frame, drop, device)[:, ib]) >= thr
    rep["invariance"] = G.invariance(score_fn, test)
    # gate: overall load + load per true family (specialization check -- expert k should dominate its family)
    if len(gate):
        rep["gate_load"] = {EXPERTS[k]: round(float(gate[:, k].mean()), 4) for k in range(len(EXPERTS))}
        rep["gate_by_family"] = {f: {EXPERTS[k]: round(float(gate[fam == f][:, k].mean()), 4)
                                     for k in range(len(EXPERTS))} for f in sorted(set(fam) - {"benign"})}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--far", type=float, default=B.FAR)
    ap.add_argument("--mitigate", action="store_true", help="group_balance + nuisance_augment, as ent_bert.run")
    args = ap.parse_args()

    gpu_guard()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    drop = B.TCP_WIN if args.mitigate else ()

    tr = B.load(args.train)
    tests = [(c, B.load([c])) for c in args.test]
    classes = sorted(set(tr["family"]))

    fit, cal = B.holdout_split(tr, args.seed)
    fit = B.sample(fit, args.mitigate, rng)
    if args.mitigate:
        fit = G.nuisance_augment(fit, share=0.5, attrs=("ttl", "src_port"), seed=args.seed)

    model, tok = train(fit, classes, drop, args.seed, device)

    cb = cal[cal["family"] == "benign"]
    thr = float(np.quantile(1 - proba(model, tok, cb, drop, device)[:, classes.index("benign")], 1 - args.far))

    out = {"tag": f"moeTrue{'_mit' if args.mitigate else ''}_far{args.far:g}_s{args.seed}",
           "classes": classes, "experts": list(EXPERTS), "train_rows": int(len(fit)),
           "cal_benign": int(len(cb)), "threshold": thr, "far_target": args.far,
           "baseline_ref": "ent/results/entTLS1_bert.json (v4np_edr_lat_s42)",
           "results": [evaluate(n, model, tok, classes, thr, t, drop, device) for n, t in tests]}

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    for e in out["results"]:
        pf = {f: v["recall"] for f, v in e["recall"].items()}
        inv = {a: v["flip_rate"] for a, v in e.get("invariance", {}).items()}
        print(f"{out['tag']} | {e['set']} | FAR {e['far']:.4f} | mean_recall {e['mean_recall']} | "
              f"macro_F1 {e['macro_f1']} | bin_F1 {e['binary_f1']['f1']} | load {e.get('gate_load')} | "
              f"flips {inv} | {pf}", flush=True)


if __name__ == "__main__":
    main()
