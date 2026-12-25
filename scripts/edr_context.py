"""
edr_context.py -- behavioural EDR context for each NetFlow record, from the SmartIR EDR agent on 10.0.12.30.

The agent runs with the host PID view (idslab-edr, edr_up.sh) and sees every lab container. Vector ships its
events into idslab-clickhouse idslab.edr_events: class 4001 type 400101 = outbound connect() with the
4-tuple and the calling pid, class 1007 type 100701 = exec with pid and parent pid. The enrichment pipeline uses edr_join: causal exact tuples with saved NAT aliases, live TCP ownership
for later segments, and a unique-PID src/dst/dport fallback within MATCH_S; ambiguous ownership is rejected.

Only behaviour of the process tree is kept -- no process name, path or command line -- so the text cannot
key on lab identities (the benign generator's script name, the Caldera agent's file name). All counts are
causal: they look only at EDR events at or before the flow start.

  edr_seen        1 if the flow was matched to a connect(), else 0 (all other columns are then -1)
  edr_anc_out     1 if a parent or grandparent of the connecting process made an outbound connection in
                  the previous ANC_S seconds: a process driven over the network spawned this one (C2 tasking)
  edr_tree_hosts  distinct destination IPs reached in the previous TREE_S seconds by processes with the same
                  parent (fan-out of one launcher: scanning, lateral movement)
  edr_par_spawn   execs by the same parent in the previous SPAWN_S seconds (tasking rate)
  edr_self_conns  outbound connects by the connecting process itself in the previous TREE_S seconds
                  (a long-lived agent reconnecting / beaconing vs. a one-shot tool)
  edr_age         seconds since the connecting process was exec'd (-1 when its exec is not in the window)

Captures before the agent started (2026-10-20, e.g. capA / capA2) get edr_seen = 0 everywhere.

Usage: IDSLAB_CH_PASSWORD=... python3 edr_context.py <flows.csv> [...]
Adds (or replaces) the EDR_COLS columns in each CSV in place; the other columns are left as they are.
"""

import os
import subprocess
import sys
from io import StringIO

import numpy as np
import pandas as pd

from flow_context import _trailing_count, _trailing_distinct

EDR_COLS = ["edr_seen", "edr_anc_out", "edr_tree_hosts", "edr_par_spawn", "edr_self_conns", "edr_age"]
MATCH_S, ANC_S, TREE_S, SPAWN_S, EXEC_LOOKBACK_S = 5.0, 600.0, 600.0, 60.0, 3600.0
LAB_NET = ("172.30.", "10.20.0.", "203.0.113.")  # old idslab + ent lab subnets


def ch(query):
    """Query ClickHouse; never include credential-bearing commands in exceptions."""
    password = os.environ["IDSLAB_CH_PASSWORD"]
    result = subprocess.run(["docker", "exec", "idslab-clickhouse", "clickhouse-client", "-u", "idslab",
                             "--password", password, "-q", query + " FORMAT TSVWithNames"],
                            capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.replace(password, "[REDACTED]")
        raise RuntimeError(f"ClickHouse query failed (exit {result.returncode}): {detail}")
    return pd.read_csv(StringIO(result.stdout), sep="\t")


def load_edr(t0, t1):
    """Outbound connects touching the lab network in [t0 - TREE_S, t1] and execs in [t0 - EXEC_LOOKBACK_S, t1]."""
    nets = (LAB_NET,) if isinstance(LAB_NET, str) else LAB_NET   # ent_prep assigns a single prefix string
    lab = ' OR '.join(f"startsWith(sip,'{n}') OR startsWith(dip,'{n}')" for n in nets)
    conn = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t,
               JSONExtractUInt(raw, 'actor', 'process', 'pid') AS pid,
               JSONExtractString(raw, 'src_endpoint', 'ip') AS sip, JSONExtractUInt(raw, 'src_endpoint', 'port') AS sport,
               JSONExtractString(raw, 'dst_endpoint', 'ip') AS dip, JSONExtractUInt(raw, 'dst_endpoint', 'port') AS dport
        FROM idslab.edr_events
        WHERE class_uid = 4001 AND type_uid = 400101
          AND time BETWEEN toDateTime64({t0 - EXEC_LOOKBACK_S}, 3) AND toDateTime64({t1}, 3)
          AND ({lab})""")
    ex = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t,
               JSONExtractUInt(raw, 'process', 'pid') AS pid,
               JSONExtractUInt(raw, 'process', 'parent_process', 'pid') AS ppid
        FROM idslab.edr_events
        WHERE class_uid = 1007 AND type_uid = 100701
          AND time BETWEEN toDateTime64({t0 - EXEC_LOOKBACK_S}, 3) AND toDateTime64({t1}, 3)""")
    return conn.sort_values("t", kind="stable"), ex.sort_values("t", kind="stable")


def _last_exec(df, pid_col, ex):
    """For each row: the latest exec of pid df[pid_col] at or before df.t -> (exec time, parent pid)."""
    left = df[["t", pid_col]].rename(columns={pid_col: "pid"}).reset_index()
    left["pid"] = left["pid"].astype(np.int64)
    m = pd.merge_asof(left.sort_values("t", kind="stable"),
                      ex.rename(columns={"t": "t_exec"}).assign(pid=ex["pid"].astype(np.int64)),
                      left_on="t", right_on="t_exec", by="pid", direction="backward")
    m = m.set_index("index").reindex(df.index)
    return m["t_exec"].to_numpy(), m["ppid"].fillna(-1).astype(np.int64).to_numpy()


def _recent_conn(t, pids, conn, window):
    """1 where process pids[i] made an outbound connect in [t[i] - window, t[i]]."""
    left = pd.DataFrame({"t": t, "pid": pids}).reset_index()
    right = pd.DataFrame({"t": conn["t"].to_numpy(float), "pid": conn["pid"].to_numpy(np.int64),
                          "t_c": conn["t"].to_numpy(float)})
    m = pd.merge_asof(left.sort_values("t", kind="stable"), right, on="t", by="pid", direction="backward",
                      tolerance=window)
    return m.set_index("index").reindex(left.index)["t_c"].notna().to_numpy() & (pids >= 0)


def connect_features(conn, ex):
    """Behaviour columns for every connect() row."""
    c = conn.reset_index(drop=True)
    t = c["t"].to_numpy(float)
    t_exec, ppid = _last_exec(c, "pid", ex)
    _, gppid = _last_exec(c.assign(ppid=ppid), "ppid", ex)
    anc = _recent_conn(t, ppid, c, ANC_S) | _recent_conn(t, gppid, c, ANC_S)
    out = pd.DataFrame({"t": t, "key": c["sip"] + ":" + c["sport"].astype(str) + ">" + c["dip"] + ":" +
                        c["dport"].astype(str)})
    out["edr_anc_out"] = anc.astype(np.int64)
    has_par = ppid >= 0
    out["edr_tree_hosts"] = np.where(has_par, _trailing_distinct(np.where(has_par, ppid, -1 - np.arange(len(c))),
                                                                 pd.factorize(c["dip"])[0], t, TREE_S), 1)
    exs = ex.sort_values("t", kind="stable")
    spawn = _spawn_counts(exs["ppid"].to_numpy(np.int64), exs["t"].to_numpy(float), ppid, t, SPAWN_S)
    out["edr_par_spawn"] = np.where(has_par, spawn, 0)
    out["edr_self_conns"] = _trailing_count(c["pid"].to_numpy(np.int64), t, TREE_S)
    out["edr_age"] = np.where(np.isnan(t_exec), -1, np.floor(t - np.nan_to_num(t_exec, nan=0))).astype(np.int64)
    return out.sort_values("t", kind="stable")


def _spawn_counts(ex_ppid, ex_t, ppid, t, window):
    """Execs with parent ppid[i] in [t[i] - window, t[i]]."""
    order = np.lexsort((ex_t, ex_ppid))
    kp, kt = ex_ppid[order], ex_t[order]
    lo = np.searchsorted(kp, ppid, "left")
    hi = np.searchsorted(kp, ppid, "right")
    out = np.zeros(len(t), dtype=np.int64)
    for i in np.flatnonzero(hi > lo):
        seg = kt[lo[i]:hi[i]]
        out[i] = np.searchsorted(seg, t[i], "right") - np.searchsorted(seg, t[i] - window, "left")
    return out


def flow_features(flows, feats):
    """EDR_COLS for each flow: its connect() matched on the 4-tuple (either orientation), nearest within MATCH_S."""
    res = pd.DataFrame(-1, index=flows.index, columns=EDR_COLS, dtype=np.int64)
    res["edr_seen"] = 0
    f = flows[["FLOW_START", "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]].copy()
    f["t"] = f["FLOW_START"].astype(float)
    fwd = f["IPV4_SRC_ADDR"].astype(str) + ":" + f["L4_SRC_PORT"].astype(str) + ">" + \
        f["IPV4_DST_ADDR"].astype(str) + ":" + f["L4_DST_PORT"].astype(str)
    rev = f["IPV4_DST_ADDR"].astype(str) + ":" + f["L4_DST_PORT"].astype(str) + ">" + \
        f["IPV4_SRC_ADDR"].astype(str) + ":" + f["L4_SRC_PORT"].astype(str)
    cols = EDR_COLS[1:]
    for key in (fwd, rev):
        todo = res.index[res["edr_seen"] == 0]
        if not len(todo):
            break
        left = pd.DataFrame({"t": f.loc[todo, "t"], "key": key.loc[todo]}).reset_index()
        m = pd.merge_asof(left.sort_values("t", kind="stable"), feats.assign(t_c=feats["t"]), on="t", by="key",
                          direction="nearest", tolerance=MATCH_S).set_index("index")
        hit = m.index[m["t_c"].notna()]
        res.loc[hit, cols] = m.loc[hit, cols].astype(np.int64).to_numpy()
        res.loc[hit, "edr_seen"] = 1
    return res


def enrich(path):
    """Back up source CSV, enrich with NAT-aware causal context, persist coverage."""
    import shutil
    from pathlib import Path
    from edr_join import port_map_for, features_for_flows, coverage_report
    backup = Path(path + ".bak-pre-edr")
    if not backup.exists():
        shutil.copy2(path, backup)
    df = pd.read_csv(path, low_memory=False).drop(columns=EDR_COLS, errors="ignore")
    t0, t1 = float(df["FLOW_START"].min()), float(df["FLOW_START"].max())
    conn, ex = load_edr(t0, t1)
    exits = ch(f"SELECT toUnixTimestamp64Milli(time)/1000 AS t, JSONExtractUInt(raw, 'process', 'pid') AS pid "
               f"FROM idslab.edr_events WHERE class_uid=1007 AND type_uid=100702 "
               f"AND time BETWEEN toDateTime64({t0-EXEC_LOOKBACK_S},3) AND toDateTime64({t1},3)")
    exits["pid"] = exits["pid"].astype(np.int64)
    edr, owners = features_for_flows(df, conn, ex, exits, port_map_for(path))
    out = pd.concat([df, edr], axis=1)
    tmp = path + ".tmp"
    out.to_csv(tmp, index=False)
    os.replace(tmp, path)
    report = coverage_report(out, owners)
    report.to_csv(path + ".edr-coverage.csv", index=False)
    owners[["method"]].value_counts().to_csv(path + ".edr-methods.csv")
    print(f"{path}: {len(conn)} connects, {len(ex)} execs; matched {out.edr_seen.mean():.2%}", flush=True)
    print(report[["Scenario", "n", "matched", "match_rate", "tcp_n", "tcp_matched"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        enrich(p)
