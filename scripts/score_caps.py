"""
score_caps.py -- score ClickHouse lab captures with a saved ChainMoE v2 checkpoint (its own thresholds, no recalibration).

Writes <ckpt minus .checkpoint>.<run>_<feed>.scores.csv.gz (columns of the trainer's dump plus Scenario) and prints
FAR, any-alert recall and correct-family recall. Then run eval_f1.py on the dumps for per-incident F1.
Usage: python3 score_caps.py <checkpoint dir> ent/<run>/<feed> [...]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import ent_bert as B
import ent_ch_chainmoe_eval as EV
import ent_chainmoe as CM
import ent_chainmoe_v2 as V2
import prod_score as P
import train_from_clickhouse as TCH
from chainv2_moe.model import CLASSES
from edr_experiment import gpu_guard

ck = Path(sys.argv[1])
gpu_guard(); TCH.connect()
pol = json.loads((ck / "policy.json").read_text())
B.LONG, B.MAXLEN = pol["long"], pol["maxlen"]
os.environ["ANC_SIDECAR"] = pol.get("anc_sidecar", "")   # the features the checkpoint was trained with
spec = tuple(pol["specialists"])
tok = AutoTokenizer.from_pretrained(ck)
model = CM.EncoderChainMoE(pol["encoder"]).to("cuda")
model.load_state_dict(torch.load(ck / "weights.pt", map_location="cuda"))
model.eval()
for cap in sys.argv[2:]:
    df = V2.load_from_clickhouse([cap], {}, use_long=pol["long"])
    p, s = EV.infer_with_specialists(model, tok, df, tuple(pol["drop"]), "cuda", specialists=spec)
    flag, fam = P.decide(p, s, pol, spec)
    d = df[["family", "Scenario", "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "FLOW_START", "edr_seen", "edr_anc_out"]].copy()
    d["FLOW_START"] = d["FLOW_START"].map("{:.3f}".format)
    d["flag"], d["pred_family"], d["g_score"] = flag, fam, 1.0 - p[:, CLASSES.index("benign")]
    for f in spec:
        d[f"s_{f}"] = s[f]
    for i, c in enumerate(CLASSES):
        d[f"p_{c}"] = p[:, i]
    out = str(ck).replace(".checkpoint", "") + f".{cap.split('/')[1]}_{cap.split('/')[2]}.scores.csv.gz"
    d.to_csv(out, index=False, float_format="%.6g")
    y = d["family"].to_numpy()
    print(f"CAP_SCORED {out} FAR {flag[y == 'benign'].mean():.4f} " + " ".join(
        f"{f}: n={int((y == f).sum())} any={flag[y == f].mean():.3f} correct={(flag & (fam == f))[y == f].mean():.3f}"
        for f in sorted(set(y) - {"benign"})), flush=True)
