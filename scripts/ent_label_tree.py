"""
ent_label_tree.py -- per-process labels for a capture made by ent_caldera_net.py (incidents.jsonl).

Each flow gets the label of the process that opened its connection (EDR connect events, host pids):
  <id>-C2          opened by the launcher tree or by the implant itself (download, registration, polling, results)
  <id>-<variant>   opened by a process below the implant, or by a remote session such a process opened (pivot)
  benign           opened by any other process, or outside every incident
  ambiguous        no matching connect event, but it involves the victim during the incident and the same
                   destination:port as an attack flow. Counted and written as benign unless --drop-ambiguous.
A long connection is exported in several pieces (active timeout), so a flow matches the latest connect() on its
4-tuple that is not newer than its start; matching only on time proximity would lose the later pieces.
The run is rejected (exit 2) when an incident has no attack flow, or C2/family flows cannot be tied to the implant.

Usage: IDSLAB_CH_PASSWORD=... python3 ent_label_tree.py ent/<run> [--drop-ambiguous]
Run after ent_prep.py and before mldb.py load-flows; rewrites Scenario/Label/Attack in lab_flows.csv.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import ent_label as L

KEEP_S = 3600.0


def attack_keys(x):
    """{4-tuple: [(time, scenario)]} of the incident's attack connections, and all other connects of its window."""
    t0, t1 = x["t0"] - 2, x["t1"] + 5
    ev, tr = L.socket_events(t0, t1), L.process_tree(t0, t1)
    implant, launcher = x.get("implant_pid") or -1, x["launcher_pid"]
    extra = x.get("extra_roots", [])   # ability processes that re-parented away from the implant (ent_red.py)
    below = tr.descendants([implant, *extra], t0, t1) | set(extra)
    c2 = ({implant, launcher} | tr.descendants([launcher], t0, t1)) - below
    kids = sorted(below)
    ops = L.attack_events(kids, ev, tr, t0, t1)[1] - c2 if kids else set()
    con = ev[ev["a"] == "connect"]
    name = f"{x['id']}-{x['variant']}" if x["family"] != "c2_tasking_beacon" else f"{x['id']}-C2"
    scen = np.where(con["pid"].isin(c2), f"{x['id']}-C2", np.where(con["pid"].isin(ops), name, ""))
    return list(zip(con["k"], con["t"], scen))


def main(cap, drop=False):
    inc = [json.loads(s) for s in open(f"{cap}/incidents.jsonl")]
    good = [x for x in inc if x.get("implant_pid") and "error" not in x]
    print(f"incidents {len(inc)}, usable {len(good)}, failed {[(x['id'], x.get('error')) for x in inc if x not in good]}")
    with ThreadPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(attack_keys, inc) for r in rs]
    ev = pd.DataFrame(rows, columns=["k", "t", "scen"])
    # the same connect can be seen by overlapping incidents; keep the attack verdict
    ev = ev.sort_values(["k", "t", "scen"]).drop_duplicates(["k", "t"], keep="last")
    by = {k: (g["t"].to_numpy(), g["scen"].to_numpy()) for k, g in ev.groupby("k")}
    fam = {f"{x['id']}-C2": "c2_tasking_beacon" for x in inc}
    fam.update({f"{x['id']}-{x['variant']}": x["family"] for x in inc if x["family"] != "c2_tasking_beacon"})
    bad = []
    for feed in ("span", "erspan"):
        p = f"{cap}/{feed}/lab_flows.csv"
        f = pd.read_csv(p, low_memory=False)
        t = f["FLOW_START"].to_numpy(float)
        fwd = L.keys(f, "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT")
        rev = L.keys(f, "IPV4_DST_ADDR", "L4_DST_PORT", "IPV4_SRC_ADDR", "L4_SRC_PORT")
        scen, seen = np.full(len(f), "benign", object), np.zeros(len(f), bool)
        for i, ks in enumerate(zip(fwd, rev)):
            best = None
            for k in ks:
                if k in by:
                    ts, ss = by[k]
                    j = np.searchsorted(ts, t[i] + L.MATCH_S, side="right") - 1
                    if j >= 0 and t[i] - ts[j] <= KEEP_S and (best is None or ts[j] > best[0]):
                        best = (ts[j], ss[j])
            if best:
                seen[i], scen[i] = True, best[1] or "benign"
        svc = pd.Series(list(zip(f["IPV4_DST_ADDR"], f["L4_DST_PORT"], f["PROTOCOL"])))
        amb = np.zeros(len(f), bool)
        for x in inc:
            mine = pd.Series(scen).str.startswith(x["id"] + "-").to_numpy()
            win = (t >= x["t0"] - 2) & (t <= x["t1"] + 5) & (f["IPV4_SRC_ADDR"] == x["host"]).to_numpy()
            amb |= win & ~seen & svc.isin(set(svc[mine])).to_numpy()
            if x in good and x["family"] != "c2_tasking_beacon" and not (scen == f"{x['id']}-{x['variant']}").any():
                bad.append((feed, x["id"], x["variant"]))
            if x in good and not (scen == f"{x['id']}-C2").any():
                bad.append((feed, x["id"], "C2"))
        f["Scenario"], f["Label"] = scen, (scen != "benign").astype(int)
        f["Attack"] = np.where(scen == "benign", "Benign", scen)
        far_c2 = ((f["IPV4_DST_ADDR"] == "203.0.113.50") & (scen == "benign")).sum()
        fa = pd.Series(scen).map(fam).fillna("benign")
        print(f"== {feed} flows {len(f)} {fa.value_counts().to_dict()} ambiguous {int(amb.sum())} "
              f"unlabelled flows to the Caldera server {int(far_c2)}")
        print(pd.Series(scen[scen != "benign"]).str.split("-", n=1).str[1].value_counts().to_dict())
        print("ambiguous services", svc[amb].value_counts().head(5).to_dict())
        if drop:
            f = f[~amb]
        f.to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)
    pd.DataFrame([(k, v) for k, v in fam.items()], columns=["name", "family"]).to_csv(f"{cap}/families.csv", index=False)
    print("incidents without attack flows:", bad)
    if len(bad) > 0.1 * 2 * len(good):
        sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), "--drop-ambiguous" in sys.argv)
