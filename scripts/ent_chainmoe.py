"""
ent_chainmoe.py -- Chain-v2 MoE head (chainv2_moe.ChainMoE) on the enterprise mini-BERT encoder.

Same experiment protocol as ent_moe_true.py so results are directly comparable: identical input text
(ent_bert.texts), data loading, run|src-IP holdout, per-family sampling, single FAR threshold calibrated on
held-out training benign, and the same evaluation including the shortcut-learning invariance check.
Only the model changes:
  * 7 per-family experts (one per attack family) instead of 5 tactic experts;
  * ChainMoE.training_loss: mixed-logit CE + gate supervision + one-vs-rest specialist losses for
    c2_tasking_beacon / exfiltration / lateral_movement + load balance;
  * class-interleaved batches, so every early batch carries every family (specialist positives present).

Usage (on 10.0.12.30, from ~/idslab):
  python3 ent_chainmoe.py ent/results/entTLS1_chainMoE.json --train <captures...> --test <captures...>
      [--mitigate] [--seed 42] [--far 0.01]
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

import bert_v2_eval as V
import ent_bert as B
import ent_moe_true as M
import shortcut_guard as G
from chainv2_moe import CLASSES, EXPERTS, ChainMoE
from edr_experiment import gpu_guard


class EncoderChainMoE(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        if getattr(cfg, "model_type", "") == "modernbert":
            cfg.reference_compile = False    # padded batches vary in length: torch.compile would recompile
        self.enc = AutoModel.from_pretrained(model_name, config=cfg)
        self.head = ChainMoE(self.enc.config.hidden_size)

    def head_outputs(self, **enc):
        return self.head(self.enc(**enc).last_hidden_state[:, 0])

    def forward(self, **enc):
        # (logits, gate_logits, gate_weights): the interface ent_moe_true.proba / evaluate expect.
        logits, gate_logits, _ = self.head_outputs(**enc)
        return logits, gate_logits, gate_logits.softmax(-1)


def interleaved_batches(y, batch, gen):
    """Shuffle each class, interleave classes round-robin, cut into batches, shuffle batch order."""
    pools = [idx[torch.randperm(len(idx), generator=gen)]
             for idx in (torch.nonzero(y == c).flatten() for c in range(len(CLASSES))) if len(idx)]
    order = [p[i] for i in range(max(len(p) for p in pools)) for p in pools if i < len(p)]
    order = torch.stack(order)
    batches = [order[s:s + batch] for s in range(0, len(order), batch)]
    return [batches[i] for i in torch.randperm(len(batches), generator=gen)]


def mixed_batches(y, batch, attack_per_batch, gen):
    """One pass over benign without replacement; each batch adds attack rows drawn round-robin across
    families (with replacement), so every batch carries attacks and the benign variety is fully used."""
    benign = torch.nonzero(y == 0).flatten()
    benign = benign[torch.randperm(len(benign), generator=gen)]
    pools = [torch.nonzero(y == c).flatten() for c in range(1, len(CLASSES))]
    pools = [p for p in pools if len(p)]
    per = batch - attack_per_batch
    out = []
    for s in range(0, len(benign), per):
        att = [pools[(s // per + k) % len(pools)] for k in range(attack_per_batch)]
        att = torch.stack([p[torch.randint(len(p), (1,), generator=gen)][0] for p in att])
        b = torch.cat([benign[s:s + per], att])
        out.append(b[torch.randperm(len(b), generator=gen)])
    return out


def train(d, classes, drop, seed, device, encoder=None, attack_per_batch=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    encoder = encoder or V.MODEL
    tok = AutoTokenizer.from_pretrained(encoder)
    model = EncoderChainMoE(encoder).to(device)
    x = B.texts(d, drop)
    y = torch.tensor([classes.index(f) for f in d["family"].to_numpy()])
    opt = torch.optim.AdamW(model.parameters(), lr=V.LR)
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    bad = 0
    for epoch in range(V.EPOCHS):
        model.train()
        total, steps = 0.0, 0
        batches = (mixed_batches(y, V.BATCH, attack_per_batch, gen) if attack_per_batch
                   else interleaved_batches(y, V.BATCH, gen))
        for b in batches:
            enc = tok([x[i] for i in b], padding=True, truncation=True, max_length=B.MAXLEN,
                      return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                outputs = model.head_outputs(**enc)
            loss = model.head.training_loss(tuple(o.float() for o in outputs), y[b].to(device))
            if not torch.isfinite(loss):
                bad += 1
                if bad > 20:
                    raise RuntimeError("loss non-finite on more than 20 batches (fp16 overflow?)")
                opt.zero_grad()
                continue
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
            if steps % 500 == 0:
                print(f"  epoch {epoch + 1} step {steps}/{len(batches)} loss {total / steps:.4f}", flush=True)
        print(f"epoch {epoch + 1}/{V.EPOCHS} loss {total / max(steps, 1):.4f} batches {steps}", flush=True)
    return model.eval(), tok


def sample_large(d, benign_n, attack_cap, rng):
    """Up to benign_n benign rows and up to attack_cap rows per attack family, without replacement."""
    parts = []
    for fam, ix in d.groupby("family").indices.items():
        cap = benign_n if fam == "benign" else attack_cap
        parts.append(rng.choice(ix, min(cap, len(ix)), replace=False))
    return d.iloc[np.sort(np.concatenate(parts))]


INV_BENIGN = 100_000             # invariance check: every attack row + this many benign rows (random, seeded)
_full_invariance = G.invariance
LOAD_COLS = ("ctx_flows", "ctx_same_svc")   # source's trailing-10 s flow volume; ctx_dst_ports (diversity) is kept
LOAD_TEST_K = 16.0                          # counterfactual load factor for the invariance check (~ entTLS1 shift)


def load_scale(d, share, kmax, seed, k=None, benign_only=False):
    """Load nuisance. For a random share of rows of every class, multiply the source's trailing flow volume by
    k ~ LogUniform(1, kmax) (or a fixed k), keeping its distinct destination ports. A busy but narrow client then
    looks like itself, so traffic volume alone cannot stand in for scanning or brute force."""
    rng = np.random.default_rng(seed)
    out = d.copy()
    m = rng.random(len(d)) < share
    if benign_only:                          # only benign rows get heavier: attacks keep their volume signal
        m &= d["family"].to_numpy() == "benign"
    f = np.full(m.sum(), k) if k else np.exp(rng.uniform(0, np.log(kmax), m.sum()))
    for c in LOAD_COLS:
        out.loc[m, c] = np.round(out.loc[m, c].to_numpy(float) * f).astype(np.int64)
    return out


def invariance_subsampled(score_fn, d, *args, **kwargs):
    """Shortcut invariance check on all attack rows plus a fixed benign subsample: the flip-rate estimate
    stays unbiased per row while the counterfactual passes cost ~10x less on million-row test sets."""
    benign = np.flatnonzero(d["family"].to_numpy() == "benign")
    if len(benign) > INV_BENIGN:
        keep = np.sort(np.concatenate([np.flatnonzero(d["family"].to_numpy() != "benign"),
                                       np.random.default_rng(0).choice(benign, INV_BENIGN, replace=False)]))
        d = d.iloc[keep]
    print(f"invariance on {len(d)} rows", flush=True)
    res = _full_invariance(score_fn, d, *args, **kwargs)
    if all(c in d for c in LOAD_COLS):       # load attribute: every row's volume x LOAD_TEST_K
        base = np.asarray(score_fn(d))
        cf = np.asarray(score_fn(load_scale(d, 1.0, None, 0, k=LOAD_TEST_K)))
        fam = d["family"].to_numpy()
        flip = float((cf != base).mean())
        res["load"] = {"flip_rate": round(flip, 4), "k": LOAD_TEST_K,
                       "recall_delta": {f: round(float(cf[fam == f].mean() - base[fam == f].mean()), 4)
                                        for f in sorted(set(fam))},
                       "grade": G._grade(flip, G.FLIP_FAIL, G.FLIP_WARN)}
    return res


DUMP_COLS = ("IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "FLOW_START",
             "edr_seen", "TLS_VERSION", "TLS_SNI", "TLS_JA3", "Scenario")


def diagnose(name, model, tok, classes, thr, test, drop, device, out_path):
    """Per-flow scores for the FP breakdown, plus an oracle threshold at 1% FAR on THIS test set.
    The oracle numbers are tuned on test data: diagnostic only, never a reportable result."""
    p = M.proba(model, tok, test, drop, device)
    ib = classes.index("benign")
    score = 1 - p[:, ib]
    att = p.copy()
    att[:, ib] = -1
    fam = test["family"].to_numpy()
    rows = test[[c for c in DUMP_COLS if c in test]].copy()
    rows.insert(0, "family", fam)
    rows["score"] = score
    rows["pred_family"] = np.array(classes)[att.argmax(1)]
    rows["flag"] = score >= thr
    path = f"{os.path.splitext(out_path)[0]}.{name.rsplit('/', 1)[-1]}.scores.csv.gz"
    rows.to_csv(path, index=False)
    benign = fam == "benign"
    oracle = float(np.quantile(score[benign], 0.99))
    flag_o = score > oracle
    rec = {f: round(float(flag_o[fam == f].mean()), 4) for f in sorted(set(fam) - {"benign"})}
    return {"scores_csv": path, "diagnostic_only_test_tuned": True, "oracle_thr_far1pct": oracle,
            "oracle_far": round(float(flag_o[benign].mean()), 4), "oracle_recall": rec,
            "oracle_mean_recall": round(float(np.mean(list(rec.values()))), 4) if rec else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--far", type=float, default=B.FAR)
    ap.add_argument("--mitigate", action="store_true", help="group_balance + nuisance_augment, as ent_bert.run")
    ap.add_argument("--encoder", default=None, help="HF encoder with the bert-uncased vocab (default: V.MODEL)")
    ap.add_argument("--benign-n", type=int, default=0, help="train on up to N benign rows (default: ent_bert.sample)")
    ap.add_argument("--attack-cap", type=int, default=20000, help="max rows per attack family with --benign-n")
    ap.add_argument("--attack-per-batch", type=int, default=16, help="attack rows per batch with --benign-n")
    ap.add_argument("--load-aug", type=float, default=0, help="load nuisance augmentation: max volume factor (0 = off)")
    ap.add_argument("--load-share", type=float, default=0.5, help="share of fitting rows given a load factor")
    ap.add_argument("--load-classes", choices=("all", "benign"), default="all",
                    help="rows eligible for the load factor: every class (nuisance) or benign only")
    args = ap.parse_args()
    if args.benign_n and args.mitigate:
        ap.error("--benign-n replaces ent_bert.sample; combine with --mitigate is not supported")

    gpu_guard()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    drop = B.TCP_WIN if args.mitigate else ()
    M.EXPERTS = EXPERTS          # evaluate()/proba() label gate columns with the module-level expert names
    G.invariance = invariance_subsampled   # ent_moe_true.evaluate calls shortcut_guard.invariance

    tr = B.load(args.train)
    tests = [(c, B.load([c])) for c in args.test]
    classes = sorted(set(tr["family"]))
    if tuple(classes) != CLASSES:
        raise SystemExit(f"training families {classes} differ from ChainMoE classes {CLASSES}")
    classes = list(CLASSES)

    fit, cal = B.holdout_split(tr, args.seed)
    if args.benign_n:
        fit = sample_large(fit, args.benign_n, args.attack_cap, rng)
    else:
        fit = B.sample(fit, args.mitigate, rng)
    if args.mitigate:
        fit = G.nuisance_augment(fit, share=0.5, attrs=("ttl", "src_port"), seed=args.seed)
    if args.load_aug:
        fit = load_scale(fit, args.load_share, args.load_aug, args.seed, benign_only=args.load_classes == "benign")
    print("fit rows per family", fit["family"].value_counts().to_dict(), flush=True)

    model, tok = train(fit, classes, drop, args.seed, device, encoder=args.encoder,
                       attack_per_batch=args.attack_per_batch if args.benign_n else 0)

    infer = torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda")
    infer.__enter__()            # fp16 inference for calibration, evaluation and diagnostics
    cb = cal[cal["family"] == "benign"]
    thr = float(np.quantile(1 - M.proba(model, tok, cb, drop, device)[:, classes.index("benign")], 1 - args.far))

    ckpt = f"{os.path.splitext(args.out)[0]}.checkpoint"     # weights + frozen policy for later gates/rescoring
    os.makedirs(ckpt, exist_ok=False)
    torch.save(model.state_dict(), os.path.join(ckpt, "weights.pt"))
    tok.save_pretrained(ckpt)
    with open(os.path.join(ckpt, "policy.json"), "w") as fh:
        json.dump({"encoder": args.encoder or V.MODEL, "classes": classes, "threshold": thr, "far_target": args.far,
                   "drop": list(drop), "seed": args.seed, "train": args.train}, fh, indent=1)
    print(f"checkpoint saved: {ckpt} | threshold {thr:.6f} on {len(cb)} calibration benign", flush=True)

    enc_tag = (args.encoder or V.MODEL).rsplit("/", 1)[-1]
    out = {"tag": (f"chainMoE{'_mit' if args.mitigate else ''}"
                   f"{f'_{enc_tag}' if args.encoder else ''}{f'_b{args.benign_n}' if args.benign_n else ''}"
                   f"{f'_load{args.load_aug:g}' if args.load_aug else ''}"
                   f"{'b' if args.load_aug and args.load_classes == 'benign' else ''}_far{args.far:g}_s{args.seed}"),
           "load_aug": args.load_aug, "load_share": args.load_share, "load_classes": args.load_classes,
           "encoder": args.encoder or V.MODEL, "benign_n": args.benign_n,
           "fit_family_counts": {k: int(v) for k, v in fit["family"].value_counts().items()},
           "classes": classes, "experts": list(EXPERTS), "train_rows": int(len(fit)),
           "cal_benign": int(len(cb)), "threshold": thr, "far_target": args.far,
           "baseline_ref": "ent/results/entTLS1_moeTrue_bTLS3.json (soft MoE, 5 tactic experts)",
           "diagnostics": [], "results": []}
    for n, t in tests:               # scores + diagnostics first: they survive if a later step dies
        dg = diagnose(n, model, tok, classes, thr, t, drop, device, args.out)
        out["diagnostics"].append(dg)
        print(f"DIAGNOSTIC(test-tuned, not a result) | {n} | oracle FAR {dg['oracle_far']} | "
              f"oracle mean_recall {dg['oracle_mean_recall']} | {dg['oracle_recall']} | {dg['scores_csv']}", flush=True)
    for n, t in tests:
        print(f"evaluating {n}", flush=True)
        out["results"].append(M.evaluate(n, model, tok, classes, thr, t, drop, device))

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
