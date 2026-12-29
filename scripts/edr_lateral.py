"""
edr_lateral.py -- lateral-movement behaviour columns for each flow from the EDR's inbound side (Accept events,
added to the agent 2026-11-18) and the exec tree. Complements edr_context.py (outbound side). Behaviour only:
no process names, paths or command lines.

  edr_in_seen    1 if the flow was matched to an accept() on its destination host (4-tuple, either orientation,
                 within MATCH_S), else 0 (the other columns are then -1)
  edr_in_spawn   processes in the session the accepted connection opened (Tree.session: the accepting
                 process's first child within SESSION_S) and its descendants, counted over SPAWN_S
                 (a remote command / interactive shell vs. a file transfer or a web request)
  edr_in_fanin   distinct remote IPs accepted by the same listening process in the previous FANIN_S
  edr_rem_anc    for the flow's outbound side: 1 if the connecting process descends (up to DEPTH execs up) from
                 a session that a remote connection opened on that host -- the hop of a pivot chain
                 (A -> B, then B -> C driven from A); -1 when the flow has no matched connect()

Usage: IDSLAB_CH_PASSWORD=... python3 edr_lateral.py <flows.csv> [...]   (adds/replaces LAT_COLS in place)
"""

import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

from edr_context import ch

LAT_COLS = ["edr_in_seen", "edr_in_spawn", "edr_in_fanin", "edr_rem_anc"]
MATCH_S, SESSION_S, SPAWN_S, FANIN_S, LOOKBACK_S, DEPTH = 5.0, 3.0, 60.0, 600.0, 3600.0, 8


LAB_NETS = ("172.30.", "10.20.0.", "203.0.113.")


def load(t0, t1):
    sock = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t, JSONExtractString(raw, 'activity_name') AS a,
               JSONExtractUInt(raw, 'actor', 'process', 'pid') AS pid,
               JSONExtractString(raw, 'src_endpoint', 'ip') AS sip, JSONExtractUInt(raw, 'src_endpoint', 'port') AS sport,
               JSONExtractString(raw, 'dst_endpoint', 'ip') AS dip, JSONExtractUInt(raw, 'dst_endpoint', 'port') AS dport
        FROM idslab.edr_events
        WHERE class_uid = 4001 AND (type_uid = 400101 OR JSONExtractString(raw, 'activity_name') = 'Accept')
          AND time BETWEEN toDateTime64({t0 - LOOKBACK_S}, 3) AND toDateTime64({t1 + SPAWN_S}, 3)""")
    sock = sock[sock["sip"].str.startswith(LAB_NETS) | sock["dip"].str.startswith(LAB_NETS)]
    sock["a"] = np.where(sock["a"] == "Accept", "accept", "connect")
    # parent links from exec and exit events (fork-only processes appear only at exit, agent >= 2026-11-18T02:59Z)
    ex = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t, type_uid, JSONExtractUInt(raw, 'process', 'pid') AS pid,
               JSONExtractUInt(raw, 'process', 'parent_process', 'pid') AS ppid
        FROM idslab.edr_events WHERE class_uid = 1007 AND type_uid IN (100701, 100702)
          AND time BETWEEN toDateTime64({t0 - LOOKBACK_S}, 3) AND toDateTime64({t1 + SPAWN_S}, 3)""")
    return sock, ex.sort_values("t", kind="stable")


class Tree:
    """Parent -> children links with the child's first-seen time, built once."""

    def __init__(self, ex):
        first = ex.groupby("pid", sort=False).agg(t=("t", "min"), ppid=("ppid", "first"))   # parent at start: a
        # process re-parented later (nohup'd implant after its launcher exits) reports the reaper at exit
        self.kids = defaultdict(list)
        for pid, (t, ppid) in zip(first.index, first.itertuples(index=False)):
            self.kids[ppid].append((t, pid))
        self.parent = dict(zip(first.index, first["ppid"]))
        self.started = dict(zip(first.index, first["t"]))

    def children(self, pid, t0, t1):
        return [c for t, c in self.kids.get(pid, ()) if t0 <= t <= t1]

    def session(self, pid, t):
        """The process serving the connection that pid accept()ed at t: pid's first child started in
        [t, t + SESSION_S] (sshd execs one child per connection; a prefork web worker forks its command's shell
        itself). None if it started none (a plain web request, a C2 server answering a beacon)."""
        c = [(tt, p) for tt, p in self.kids.get(pid, ()) if t - 0.05 <= tt <= t + SESSION_S]
        return min(c)[1] if c else None

    def descendants(self, roots, t0, t1):
        seen, todo = set(roots), list(roots)
        while todo:
            for c in self.children(todo.pop(), t0, t1):
                if c not in seen:
                    seen.add(c)
                    todo.append(c)
        return seen - set(roots)


def features(sock, ex):
    tr = Tree(ex)
    acc = sock[sock["a"] == "accept"].sort_values("t", kind="stable").reset_index(drop=True)
    con = sock[sock["a"] == "connect"].reset_index(drop=True)
    roots = [[s] if (s := tr.session(p, t)) is not None else [] for p, t in zip(acc["pid"], acc["t"])]
    acc["spawn"] = [len(r) + len(tr.descendants(r, t, t + SPAWN_S)) for r, t in zip(roots, acc["t"])]
    fan = np.zeros(len(acc), np.int64)
    hist = defaultdict(list)
    for i, (pid, t, ip) in enumerate(zip(acc["pid"], acc["t"], acc["sip"])):
        h = [(tt, pp) for tt, pp in hist[pid] if tt >= t - FANIN_S] + [(t, ip)]
        hist[pid] = h
        fan[i] = len({pp for _, pp in h})
    acc["fanin"] = fan
    remote = {}   # process -> time its remote session started
    for r, t in zip(roots, acc["t"]):
        for p in set(r) | tr.descendants(r, t, t + LOOKBACK_S):
            remote.setdefault(p, t)

    def rem(pid, t):
        for _ in range(DEPTH):
            if pid in remote and remote[pid] <= t:
                return 1
            pid = tr.parent.get(pid)
            if pid is None:
                return 0
        return 0
    con["rem"] = [rem(p, t) for p, t in zip(con["pid"], con["t"])]
    for d in (acc, con):
        d["key"] = d["sip"] + ":" + d["sport"].astype(str) + ">" + d["dip"] + ":" + d["dport"].astype(str)
    return acc, con


def _match(flows, ev, cols):
    """Nearest event of the same 4-tuple (either orientation) within MATCH_S -> ev[cols] per flow (NaN if none)."""
    f = flows[["FLOW_START", "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"]].copy()
    f["t"] = f["FLOW_START"].astype(float)
    out = pd.DataFrame(np.nan, index=flows.index, columns=cols)
    for a, ap, b, bp in (("IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT"),
                         ("IPV4_DST_ADDR", "L4_DST_PORT", "IPV4_SRC_ADDR", "L4_SRC_PORT")):
        todo = out.index[out[cols[0]].isna()]
        if not len(todo) or not len(ev):
            break
        left = pd.DataFrame({"t": f.loc[todo, "t"], "key": f.loc[todo, a].astype(str) + ":" + f.loc[todo, ap].astype(str)
                             + ">" + f.loc[todo, b].astype(str) + ":" + f.loc[todo, bp].astype(str)}).reset_index()
        m = pd.merge_asof(left.sort_values("t", kind="stable"),
                          ev[["t", "key"] + cols].sort_values("t", kind="stable").assign(t_e=lambda d: d["t"]),
                          on="t", by="key", direction="nearest", tolerance=MATCH_S).set_index("index")
        hit = m.index[m["t_e"].notna()]
        out.loc[hit, cols] = m.loc[hit, cols].to_numpy()
    return out


def flow_columns(flows):
    t0, t1 = float(flows["FLOW_START"].min()), float(flows["FLOW_START"].max())
    sock, ex = load(t0, t1)
    acc, con = features(sock, ex)
    a = _match(flows, acc, ["spawn", "fanin"])
    c = _match(flows, con, ["rem"])
    seen = a["spawn"].notna()
    return pd.DataFrame({
        "edr_in_seen": seen.astype(np.int64),
        "edr_in_spawn": a["spawn"].fillna(-1).astype(np.int64),
        "edr_in_fanin": a["fanin"].fillna(-1).astype(np.int64),
        "edr_rem_anc": c["rem"].fillna(-1).astype(np.int64),
    }, index=flows.index)


def enrich(path):
    df = pd.read_csv(path, low_memory=False).drop(columns=LAT_COLS, errors="ignore")
    out = pd.concat([df, flow_columns(df)], axis=1)
    out.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    lab = out["Scenario"].ne("benign")
    print(f"{path}: inbound matched {out['edr_in_seen'].mean():.1%}; rem_anc=1 attack "
          f"{out.loc[lab, 'edr_rem_anc'].eq(1).mean():.1%} benign {out.loc[~lab, 'edr_rem_anc'].eq(1).mean():.1%}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        enrich(p)
