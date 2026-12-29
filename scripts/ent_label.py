"""
ent_label.py -- provenance relabelling of an enterprise-lab capture (ent_campaign.py) with the EDR process tree.

pcap2nf labels a flow with a step when one endpoint is a step attacker IP and the flow starts in the step window.
On the compromised workstation benign activity keeps running during a step (pausing it would be a shortcut),
and a C2 implant acts from hosts that are not in attacker_ips, so the IP/window label is refined per step that
has root pids (scenarios.csv "root": space-separated host pids of the step's process trees):

  attack tree   root and every process started below it (exec/exit parent links) during
                [start - 5 s, end + TAIL_S], followed across hosts: an accept() whose 4-tuple matches a
                connect() of the tree is the attack's, and the session it opened on the target (the
                accepting process's first child, edr_lateral.Tree.session) joins the tree with its
                descendants; repeated until the tree stops growing (A -> B -> C pivots, DVWA command
                injection -> web worker -> shell -> implant)
  promote       a flow whose 4-tuple matches a connect() or accept() of an attack-tree process within MATCH_S
                gets the step's label, whatever its IPs
  demote        a flow labelled with the step by IP/window that matches a connect() of a process outside the
                attack tree goes back to benign (an accept() alone never demotes: it names only the server)
  unknown       flows with no matching socket event (raw-socket scans, ICMP, unconnected UDP) keep the
                IP/window label; their count is reported per step

  forged        flows with no lab endpoint (macof's random addresses) inside an l2_attack step window get
                that step's label (forged())

Writes the relabelled lab_flows.csv in place (backup lab_flows.csv.iplabel) and label_report.csv.
Usage: IDSLAB_CH_PASSWORD=... python3 ent_label.py <capture dir with span/ and erspan/>
"""

import os
import shutil
import sys

import numpy as np
import pandas as pd

from edr_context import ch
from edr_lateral import Tree

MATCH_S, TAIL_S = 5.0, 60.0


def socket_events(t0, t1):
    """Outbound connects and inbound accepts in [t0, t1]: t, a (connect/accept), pid, and the 4-tuple as seen
    on the wire (initiator first)."""
    ev = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t, JSONExtractString(raw, 'activity_name') AS a,
               JSONExtractUInt(raw, 'actor', 'process', 'pid') AS pid,
               JSONExtractString(raw, 'src_endpoint', 'ip') AS sip, JSONExtractUInt(raw, 'src_endpoint', 'port') AS sport,
               JSONExtractString(raw, 'dst_endpoint', 'ip') AS dip, JSONExtractUInt(raw, 'dst_endpoint', 'port') AS dport
        FROM idslab.edr_events
        WHERE class_uid = 4001 AND (type_uid = 400101 OR JSONExtractString(raw, 'activity_name') = 'Accept')
          AND time BETWEEN toDateTime64({t0}, 3) AND toDateTime64({t1}, 3)""")
    ev["a"] = np.where(ev["a"] == "Accept", "accept", "connect")
    ev["k"] = keys(ev, "sip", "sport", "dip", "dport")
    return ev.reset_index(drop=True)


def process_tree(t0, t1):
    """Tree of exec AND exit parent links in [t0, t1]: a process that only forked (a pipeline subshell, $(...),
    hydra's workers) has no exec event, but every process reports its parent when it exits."""
    ex = ch(f"""
        SELECT toUnixTimestamp64Milli(time) / 1000 AS t, JSONExtractUInt(raw, 'process', 'pid') AS pid,
               JSONExtractUInt(raw, 'process', 'parent_process', 'pid') AS ppid
        FROM idslab.edr_events WHERE class_uid = 1007 AND type_uid IN (100701, 100702)
          AND time BETWEEN toDateTime64({t0}, 3) AND toDateTime64({t1}, 3)""")
    return Tree(ex.sort_values("t", kind="stable"))


def attack_events(roots, ev, tr, t0, t1):
    """Mask over ev of the step's socket events and the attack-tree pids, following the attack across hosts."""
    pids = set(roots) | tr.descendants(roots, t0, t1)
    is_acc, accepted = (ev["a"] == "accept").to_numpy(), set()
    while True:
        ck = set(ev.loc[(ev["a"] == "connect") & ev["pid"].isin(pids), "k"])
        new = [i for i in np.flatnonzero(is_acc & ev["k"].isin(ck).to_numpy()) if i not in accepted]
        if not new:
            break
        accepted.update(new)
        for i in new:
            sess = tr.session(ev["pid"].iat[i], ev["t"].iat[i])
            if sess is not None:
                pids |= {sess} | tr.descendants([sess], ev["t"].iat[i], t1)
    mask = ev["pid"].isin(pids).to_numpy().copy()
    mask[list(accepted)] = True
    return mask, pids


def keys(df, a, ap, b, bp):
    return df[a].astype(str) + ":" + df[ap].astype(str) + ">" + df[b].astype(str) + ":" + df[bp].astype(str)


def relabel(flows, scen):
    f = flows.copy()
    t = f["FLOW_START"].astype(float).to_numpy()
    fwd = keys(f, "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT")
    rev = keys(f, "IPV4_DST_ADDR", "L4_DST_PORT", "IPV4_SRC_ADDR", "L4_SRC_PORT")
    report = []
    for _, s in scen.iterrows():
        if pd.isna(s.get("root")) or str(s["root"]).strip() in ("", "nan"):
            continue
        t0, t1 = float(s["start"]) - 5, float(s["end"]) + TAIL_S
        ev = socket_events(t0 - MATCH_S, t1 + MATCH_S)
        roots = [int(float(r)) for r in str(s["root"]).split()]
        is_att, pids = attack_events(roots, ev, process_tree(t0, t1 + TAIL_S), t0, t1 + TAIL_S)
        # demotion needs the initiator: a connect() by a process outside the tree. An accept() only names the
        # server process, which says nothing about who opened the connection (and agents before l2d dropped
        # repeated connects of one process to one service within 1 s, leaving only the accept)
        att, oth = ev[is_att], ev[~is_att & (ev["a"] == "connect").to_numpy()]
        win = (t >= t0) & (t <= t1 + MATCH_S)

        def matched(evs):
            m = np.zeros(len(f), bool)
            if not len(evs):
                return m
            times = evs.groupby("k")["t"].apply(np.array).to_dict()
            for i in np.flatnonzero(win):
                for key in (fwd.iat[i], rev.iat[i]):
                    ts = times.get(key)
                    if ts is not None and np.abs(ts - t[i]).min() <= MATCH_S:
                        m[i] = True
                        break
            return m

        m_att, m_oth = matched(att), matched(oth)
        was = (f["Scenario"] == s["name"]).to_numpy()
        promote = m_att & ~was
        demote = was & ~m_att & m_oth
        f.loc[promote, "Scenario"] = s["name"]
        f.loc[demote, "Scenario"] = "benign"
        report.append({"step": s["name"], "tree_pids": len(pids), "ip_window": int(was.sum()),
                       "promoted": int(promote.sum()), "demoted": int(demote.sum()),
                       "unknown_kept": int((was & ~m_att & ~m_oth).sum()),
                       "final": int((f["Scenario"] == s["name"]).sum())})
    return f, pd.DataFrame(report)


LAB_NETS = ("10.20.0.", "203.0.113.", "10.99.0.")


def forged(flows, scen):
    """Flows with no endpoint in a lab network can only come from forged frames (macof sends random IPs and
    MACs); pcap2nf saw no attacker IP in them and called them benign. Those inside an l2_attack step window get
    that step's label; returns (flows, {step: count})."""
    f, out = flows.copy(), {}
    alien = ~(f["IPV4_SRC_ADDR"].astype(str).str.startswith(LAB_NETS) |
              f["IPV4_DST_ADDR"].astype(str).str.startswith(LAB_NETS))
    t = f["FLOW_START"].astype(float)
    for _, s in scen[scen["family"] == "l2_attack"].iterrows():
        m = alien & t.between(float(s["start"]) - 1, float(s["end"]) + MATCH_S) & (f["Scenario"] == "benign")
        f.loc[m, "Scenario"] = s["name"]
        out[s["name"]] = int(m.sum())
    left = int((alien & (f["Scenario"] == "benign")).sum())
    if left:
        print(f"warning: {left} benign flows with no lab endpoint outside every l2 step window")
    return f, out


def main(cap):
    scen = pd.read_csv(f"{cap}/scenarios.csv")
    for feed in ("span", "erspan"):
        p = f"{cap}/{feed}/lab_flows.csv"
        if not os.path.exists(p):
            continue
        if not os.path.exists(p + ".iplabel"):
            shutil.copy2(p, p + ".iplabel")
        flows = pd.read_csv(p + ".iplabel", low_memory=False)
        out, rep = relabel(flows, scen)
        if "step" not in rep:                  # benign-only capture: no attack steps to report
            rep = pd.DataFrame(columns=["step"])
        out, forg = forged(out, scen)
        rep["forged"] = rep["step"].map(forg).fillna(0).astype(int)
        rep["final"] = rep["step"].map(out["Scenario"].value_counts()).fillna(0).astype(int)
        out.to_csv(p + ".tmp", index=False)
        os.replace(p + ".tmp", p)
        rep.to_csv(f"{cap}/{feed}/label_report.csv", index=False)
        print(f"== {feed}\n{rep.to_string(index=False)}")


if __name__ == "__main__":
    main(sys.argv[1])
