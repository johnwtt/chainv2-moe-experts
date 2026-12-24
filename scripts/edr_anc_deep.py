"""
edr_anc_deep.py -- edr_anc_out with the ancestor walk extended from 2 to DEPTH levels, as sidecar arrays.

edr_context/edr_join look at the parent and grandparent only. A tool started by an implant through a shell and a
wrapper (implant > sh > sshpass > scp > ssh) sits 4 levels down, so its link to the process that talks to the C2
was invisible (netPilot1: edr_anc_out was 0 for every lateral-movement flow). Same socket ownership, same meaning
(some ancestor made an outbound connection in the previous ANC_S seconds), only events at or before the flow.

Writes ent/anc8/<run>_<feed>.npy, row-aligned with lab_flows.csv; -1 where edr_seen is 0. Nothing else is changed:
ent_chainmoe_v2.py uses the arrays only when env ANC_SIDECAR points to the directory.
Usage: IDSLAB_CH_PASSWORD=... python3 edr_anc_deep.py <run> [...]
"""
import os
import sys

import numpy as np
import pandas as pd

import edr_context as C
import edr_join as J

DEPTH, OUT = 8, "ent/anc8"


def deep_anc(flows, conn, ex, exits, ports):
    own = J.fallback_unique_pid(flows, conn, J.match_owners(flows, conn, ex, exits, ports), ports)
    hit = own["owner"].ge(0).to_numpy()
    out = np.full(len(flows), -1, np.int8)
    t = flows.loc[hit, "FLOW_START"].to_numpy(float)
    cur = own.loc[hit, "pid"].to_numpy(np.int64)
    c, found = conn.reset_index(drop=True), np.zeros(int(hit.sum()), bool)
    for _ in range(DEPTH):
        _, cur = C._last_exec(pd.DataFrame({"t": t, "pid": cur}), "pid", ex)
        found |= C._recent_conn(t, cur, c, C.ANC_S)
    out[hit] = found
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    C.LAB_NET = "10.20.0."
    for run in sys.argv[1:]:
        ev = None
        for feed in ("span", "erspan"):
            p = f"ent/{run}/{feed}/lab_flows.csv"
            f = pd.read_csv(p, low_memory=False)
            if ev is None:          # both feeds mirror the same traffic: one EDR read serves both
                t0, t1 = f["FLOW_START"].min() - 60, f["FLOW_START"].max() + 60
                conn, ex = C.load_edr(t0, t1)
                exits = C.ch(f"SELECT toUnixTimestamp64Milli(time)/1000 AS t, JSONExtractUInt(raw,'process','pid') AS pid "
                             f"FROM idslab.edr_events WHERE class_uid=1007 AND type_uid=100702 AND time BETWEEN "
                             f"toDateTime64({t0 - C.EXEC_LOOKBACK_S},3) AND toDateTime64({t1},3)").astype({"pid": np.int64})
                ev = conn, ex, exits
            a = deep_anc(f, *ev, J.port_map_for(p)) if len(ev[0]) else np.full(len(f), -1, np.int8)
            np.save(f"{OUT}/{run}_{feed}.npy", a)
            att, old = f["Scenario"].ne("benign").to_numpy(), f["edr_anc_out"].to_numpy() if "edr_anc_out" in f else a
            s = a >= 0
            print(f"{run}/{feed} matched {s.mean():.3f} (old {(old >= 0).mean():.3f}) deep attack {(a[s & att] == 1).mean():.3f} "
                  f"benign {(a[s & ~att] == 1).mean():.4f} | old attack {(old[att & (old >= 0)] == 1).mean():.3f} "
                  f"benign {(old[~att & (old >= 0)] == 1).mean():.4f}", flush=True)
            if run.startswith("net"):
                g = pd.DataFrame({"v": f["Scenario"].str.split("-", n=1).str[-1], "a": a})[s]
                print(g.groupby("v")["a"].agg(["size", "mean"]).round(3).T.to_string(), flush=True)
