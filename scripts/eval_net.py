"""
eval_net.py -- v8/v9 comparison on the Caldera test captures (scores from score_caps.py + incidents.jsonl). (Claude)

F1 unit = (host, 15-minute window), as eval_f1.py, but macro-F1 and "min" cover only the classes that occur in the
capture (benign + 4 Caldera families); alerts of other families still cost precision through the benign class.
Also reported: FAR per benign flow, FAR split by management-agent-like flows (deep ancestor feature set) and the
rest, and detection per Caldera incident (any alert / right family on that incident's own flows), seen vs unseen.
Usage: python3 eval_net.py <run>[,<run>...] v8 v9
"""
import glob, json, sys
import numpy as np, pandas as pd
import eval_f1 as E
FAM = ["c2_tasking_beacon", "exfiltration", "lateral_movement", "recon_scan"]
runs, vers = sys.argv[1].split(","), sys.argv[2:]
for v in vers:
    for feed in ("span", "erspan"):
        parts, incs = [], {}
        for r in runs:
            d = pd.read_csv(f"ent/results/chainMoE_{v}.{r}_{feed}.scores.csv.gz", low_memory=False)
            f = pd.read_csv(f"ent/{r}/{feed}/lab_flows.csv", usecols=["Scenario", "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "FLOW_START"], low_memory=False)
            if "Scenario" not in d:
                k = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"] + [c for c in ("L4_SRC_PORT", "L4_DST_PORT") if c in d]
                for x in (d, f): x["_t"] = (x["FLOW_START"].astype(float) * 1000).round().astype("int64")
                n = len(d); d = d.merge(f[k + ["_t", "Scenario"]].drop_duplicates(k + ["_t"]), on=k + ["_t"], how="left")
                assert len(d) == n
                miss = d["Scenario"].isna().mean()
                if miss > 0.001: print(f"WARNING {r} {feed}: {miss:.2%} flows without scenario")
            d["inc"] = r + "/" + d["Scenario"].fillna("benign").astype(str).str.split("-").str[0]
            parts.append(d)
            for l in open(f"ent/{r}/incidents.jsonl"):
                x = json.loads(l); incs[f"{r}/{x['id']}"] = x
        d = pd.concat(parts, ignore_index=True); y = d["family"].to_numpy(); fl = d["flag"].to_numpy(bool)
        p = np.where(fl, d["pred_family"], "benign"); b = y == "benign"
        print(f"\n===== {v} {feed} {','.join(runs)}: FAR {fl[b].mean():.4f} ({fl[b].sum()}/{b.sum()})")
        print("  benign alerts by family", pd.Series(p[b & fl]).value_counts().to_dict())
        for title, rows in (("per flow", E.per_flow(y, p)), ("per incident host x 15 min", E.per_incident(d, y, p, 900.0))):
            c = [k for k in ["benign"] + FAM if rows[k]["n"]]
            print(f"  {title}: macro-F1 {np.mean([rows[k]['f1'] for k in c]):.3f}  mean recall(attack) "
                  f"{np.mean([rows[k]['recall'] for k in c if k != 'benign']):.3f}  min F1 {min(rows[k]['f1'] for k in c):.3f}")
            print("    " + " | ".join(f"{k[:12]} n={rows[k]['n']} P{rows[k]['precision']:.2f} R{rows[k]['recall']:.2f} F{rows[k]['f1']:.2f}" for k in c))
        out = []
        for i, x in incs.items():
            for fam in {x["family"], "c2_tasking_beacon"}:
                m = (d["inc"] == i).to_numpy() & (y == fam)
                if m.any():
                    out.append((fam, x["variant"] if fam == x["family"] else "C2 channel", x["unseen_variant"] and fam == x["family"],
                                fl[m].any(), (p[m] == fam).any(), fl[m].mean()))
        o = pd.DataFrame(out, columns=["family", "variant", "unseen", "any", "right", "flow_recall"])
        print(o.groupby(["family", "unseen", "variant"]).agg(n=("any", "size"), any=("any", "mean"), right=("right", "mean"), flow_recall=("flow_recall", "mean")).round(2).to_string())
        print(o.groupby("unseen").agg(n=("any", "size"), any=("any", "mean"), right=("right", "mean")).round(3).to_string())
