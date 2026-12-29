"""
ent_hist.py -- flow history as extra model input: up to 6 earlier flows opened by an ANCESTOR process of the flow's
process, then the 10 latest earlier flows of the same source host. (Claude)

One flow on its own cannot tell an administrator's nmap from an implant's nmap. The history shows what the process
that launched the tool did on the network before (a beacon, a management agent, nothing).

Every item is seven small numbers, no address, port number, process name or absolute time:
  rel   a = opened by an ancestor process, s = same process, k = shares an ancestor at most 3 levels up, o = other/unknown
  proto t/u/i, gap = log2 bucket of seconds before this flow, same destination host 0/1, same destination port 0/1,
  log2 bytes sent / received, "x" while the earlier flow was still open when this flow ended
Causal: only flows that started earlier are used, at most WINDOW seconds back.

Two versions are stored per flow: with process relations, and host-only (every rel = o, no ancestor part). The text
uses the host-only one when edr_seen is 0, so EDR dropout, blanked captures and production flows (no agent) are
treated alike.

Forked shell copies, which the agent does not report, are linked back to their shell first (repair_links).

Arrays ent/hist16/<run>_<feed>.npy (rows, 2, ITEMS, FIELDS) int8 are row-aligned with lab_flows.csv.
Usage: IDSLAB_CH_PASSWORD=... python3 ent_hist.py <run> [...]
"""
import os
import sys

import numpy as np
import pandas as pd

ANC = "ent/anc8r"      # deep ancestor feature on the repaired chains (ANC_SIDECAR)
OUT, WINDOW, LEVELS, N_ANC, N_RECENT = "ent/hist16", 600.0, 8, 6, 10
ITEMS, FIELDS = N_ANC + N_RECENT, 7
MAXLEN = 512
REL = np.array(["", "a", "s", "k", "o"])
STORE, _offset = [], 0


def _log2(x):
    return np.floor(np.log2(np.maximum(x, 0) + 1)).astype(np.int8)


def _items(f, i_rows, J, rel):
    """Encode history rows J (n, k; -1 = none) of flows i_rows."""
    t, end = f["t"], f["end"]
    ok = J >= 0
    j = np.where(ok, J, 0)
    i = i_rows[:, None]
    done = end[j] <= end[i]
    x = np.stack([rel, f["proto"][j], _log2(t[i] - t[j]), f["dip"][j] == f["dip"][i], f["dport"][j] == f["dport"][i],
                  np.where(done, _log2(f["ib"][j]), -1), np.where(done, _log2(f["ob"][j]), -1)], axis=-1).astype(np.int8)
    x[~ok] = 0
    return x


def _recent(f):
    """The N_RECENT latest earlier flows of the same source host, newest first."""
    n = len(f["t"])
    order = np.lexsort((np.arange(n), f["t"], f["src"]))
    J = np.full((n, N_RECENT), -1, np.int64)
    for k in range(1, N_RECENT + 1):
        if n <= k:
            break
        a, b = order[k:], order[:-k]
        ok = (f["src"][a] == f["src"][b]) & (f["t"][b] < f["t"][a]) & (f["t"][a] - f["t"][b] <= WINDOW)
        J[a[ok], k - 1] = b[ok]
    return J


def _ancestor(f, P):
    """The N_ANC latest earlier flows opened by any ancestor process, newest first."""
    n, own = len(f["t"]), P[:, 0]
    rows = np.flatnonzero(own >= 0)
    if not len(rows):
        return np.full((n, N_ANC), -1, np.int64)
    rows = rows[np.lexsort((f["t"][rows], own[rows]))]
    pids, start = np.unique(own[rows], return_index=True)
    stop = np.append(start[1:], len(rows))
    cand = np.full((n, LEVELS, N_ANC), -1, np.int64)
    for lv in range(1, LEVELS + 1):
        k = np.searchsorted(pids, P[:, lv])
        k[k == len(pids)] = 0
        q = np.flatnonzero((P[:, lv] >= 0) & (pids[k] == P[:, lv]))
        by = pd.Series(q).groupby(k[q]).indices
        for g, ix in by.items():
            seg = rows[start[g]:stop[g]]
            pos = np.searchsorted(f["t"][seg], f["t"][q[ix]], "left")
            for m in range(N_ANC):
                has = pos - 1 - m >= 0
                cand[q[ix][has], lv - 1, m] = seg[pos[has] - 1 - m]
    c = cand.reshape(n, -1)
    tc = np.where(c >= 0, f["t"][np.maximum(c, 0)], -np.inf)
    tc[f["t"][:, None] - tc > WINDOW] = -np.inf
    top = np.argsort(-tc, axis=1, kind="stable")[:, :N_ANC]
    return np.where(np.isfinite(np.take_along_axis(tc, top, 1)), np.take_along_axis(c, top, 1), -1)


def encode(df, P=None):
    """(rows, 2, ITEMS, FIELDS): [:, 0] with process relations, [:, 1] host only."""
    t = df["FLOW_START"].to_numpy(float)
    f = {"t": t, "end": t + df["FLOW_DURATION_MILLISECONDS"].to_numpy(float) / 1000,
         "src": pd.factorize(df["IPV4_SRC_ADDR"])[0], "dip": df["IPV4_DST_ADDR"].astype(str).to_numpy(),
         "dport": df["L4_DST_PORT"].to_numpy(np.int64), "ib": df["IN_BYTES"].to_numpy(float),
         "ob": df["OUT_BYTES"].to_numpy(float),
         "proto": df["PROTOCOL"].map({6: 0, 17: 1}).fillna(2).to_numpy(np.int8)}
    n, rows = len(df), np.arange(len(df))
    f["dip"] = pd.factorize(f["dip"])[0]
    out = np.zeros((n, 2, ITEMS, FIELDS), np.int8)
    J = _recent(f)
    out[:, 1, :N_RECENT] = _items(f, rows, J, np.full(J.shape, 4))
    if P is None:
        out[:, 0] = out[:, 1]
        return out
    A = _ancestor(f, P)
    rel = np.full(J.shape, 4)
    for s in range(0, n, 20000):
        j = J[s:s + 20000]
        pi, pj = P[s:s + 20000], np.where(j[..., None] >= 0, P[np.maximum(j, 0)], -2)
        kin = ((pi[:, None, 1:4, None] == pj[:, :, None, :]) & (pi[:, None, 1:4, None] >= 0)).any((2, 3))
        same = (pi[:, None, 0] == pj[:, :, 0]) & (pi[:, None, 0] >= 0)
        rel[s:s + 20000] = np.where(same, 2, np.where(kin, 3, 4))
    # a flow already listed as an ancestor's flow is not repeated in the recent part
    J = np.where((J[:, :, None] == A[:, None, :]).any(2), -1, J)
    out[:, 0, :N_ANC] = _items(f, rows, A, np.ones(A.shape, int))
    out[:, 0, N_ANC:] = _items(f, rows, J, rel)
    return out


def register(arr):
    """Keep an encoded array for text building; returns the hist_id of each of its rows."""
    global _offset
    ids = np.arange(_offset, _offset + len(arr))
    STORE.append((_offset, arr))
    _offset += len(arr)
    return ids


def history_text(ids, seen):
    """History words for rows with these hist_ids; -1 = no history stored."""
    starts = np.array([s for s, _ in STORE])
    ids, seen = np.asarray(ids, np.int64), np.asarray(seen) == 1
    x = np.zeros((len(ids), ITEMS, FIELDS), np.int8)
    which = np.searchsorted(starts, ids, "right") - 1
    for w in np.unique(which[ids >= 0]):
        m = np.flatnonzero((which == w) & (ids >= 0))
        x[m] = STORE[w][1][ids[m] - starts[w], np.where(seen[m], 0, 1)]
    num = {v: str(v) for v in range(128)}
    num[-1] = "x"
    out = []
    for row in x.tolist():
        w = [f" {REL[r]} {'tui'[p]} {num[g]} {d} {q} {num[a]} {num[b]}" for r, p, g, d, q, a, b in row if r]
        out.append(" hist" + (",".join(w) if w else " none"))
    return out


def fix_padding_nan():
    """transformers 4.48 ModernBERT: with more than 64 padding tokens the local attention of a padding token has
    nothing left to attend to, its softmax is NaN and spreads to the whole batch. Letting every token attend to
    itself removes the NaN; real tokens already do, and nothing attends to padding, so their result is unchanged."""
    from transformers.models.modernbert.modeling_modernbert import ModernBertModel as M
    if getattr(M, "_self_attention_fix", False):
        return
    base = M._update_attention_mask

    def update(self, *a, **k):
        out = base(self, *a, **k)
        return tuple(m if m is None else m.clone().diagonal_scatter(m.new_zeros(m.shape[:-1]), dim1=-2, dim2=-1)
                     for m in out)
    M._update_attention_mask, M._self_attention_fix = update, True


def install(B):
    """Make ent_bert.texts append the history (rows need the column hist_id)."""
    fix_padding_nan()
    base = B.texts

    def texts(df, drop):
        if "hist_id" not in df:
            raise KeyError("hist_id: the frame was loaded without history")
        B.MAXLEN = MAXLEN        # the tools set 384 for the long text; every tokenizer call follows a texts() call
        return [a + b for a, b in zip(base(df, drop), history_text(df["hist_id"], df["edr_seen"]))]
    B.texts, B.MAXLEN = texts, MAXLEN


def attach(df, cap):
    """hist_id for a frame holding every row of capture ent/<run>/<feed> in file order."""
    _, run, feed = cap.split("/")
    a = np.load(f"{OUT}/{run}_{feed}.npy", mmap_mode="r")
    if len(a) != len(df):
        raise ValueError(f"{run}_{feed}: {len(a)} history rows for {len(df)} flows")
    return register(a)


CMD = "substring(replaceRegexpAll(JSONExtractString(raw,'{}','cmd_line'),'[^A-Za-z0-9/._=+ -]','?'),1,200)"


def load_shells(t0, t1):
    """(shell execs t, pid, cmd; first exec by each parent process t, ppid, cmd of the parent). The command lines
    only join processes to each other (repair_links); they are never a feature."""
    import edr_context as C
    where = (f"FROM idslab.edr_events WHERE class_uid=1007 AND type_uid=100701 AND time BETWEEN "
             f"toDateTime64({t0 - C.EXEC_LOOKBACK_S},3) AND toDateTime64({t1},3)")
    ts, pid = "toUnixTimestamp64Milli(time)/1000", "JSONExtractUInt(raw,'{}','pid')"
    sh = C.ch(f"SELECT {ts} AS t, {pid.format('process')} AS pid, {CMD.format('process')} AS cmd {where} AND "
              f"match(JSONExtractString(raw,'process','name'),'^(sh|bash|dash|ash|zsh|ksh|perl|python[0-9.]*)$')")
    par = C.ch(f"SELECT min({ts}) AS t, JSONExtractUInt(raw,'actor','process','pid') AS ppid, "
               f"{CMD.format("actor','process")} AS cmd "
               f"{where} GROUP BY ppid, cmd")
    return sh, par


def repair_links(sh, par):
    """Extra (t, pid, ppid) rows for processes that were forked but never exec'd.

    A shell runs pipes, loops and ( ... ) in forked copies of itself. The agent reports only execs, so such a copy
    has no parent and the chain tool -> shell -> implant breaks there. The copy keeps the command line of the shell
    it came from: its parent is the latest earlier shell exec with that command line. An exec event holds only the
    first 4 arguments, 47 characters each, so its command line is compared as a prefix."""
    from bisect import bisect_right
    from collections import defaultdict
    sh = sh.dropna().sort_values("t", kind="stable")
    par = par[par["ppid"] > 0].dropna()
    own, pool = defaultdict(list), defaultdict(list)
    for t, pid, cmd in zip(sh["t"], sh["pid"], sh["cmd"].astype(str)):
        own[pid].append((t, cmd))
        pool[cmd[:12]].append((t, pid, cmd))
    times = {k: [x[0] for x in v] for k, v in pool.items()}
    out = []
    for t, pid, cmd in zip(par["t"], par["ppid"], par["cmd"].astype(str)):
        if any(tx <= t and cmd.startswith(c) for tx, c in own.get(pid, ())):
            continue                                   # has its own exec: its parent is known
        c = pool.get(cmd[:12], ())
        for t2, p2, c2 in reversed(c[:bisect_right(times.get(cmd[:12], []), t)]):
            if p2 < pid and cmd.startswith(c2):
                out.append((t - 1e-3, pid, p2))
                break
    return pd.DataFrame(out, columns=["t", "pid", "ppid"]).astype({"t": float, "pid": np.int64, "ppid": np.int64})


def owner_chains(flows, conn, ex, exits, ports, links=None):
    """(rows, LEVELS + 1) pids: the process that opened the flow, its parent, ...; -1 = unknown.
    links (repair_links) only extend the walk up; who owns a flow is decided without them."""
    import edr_context as C
    import edr_join as J
    P = np.full((len(flows), LEVELS + 1), -1, np.int64)
    if not len(conn):
        return P
    own = J.fallback_unique_pid(flows, conn, J.match_owners(flows, conn, ex, exits, ports), ports)
    hit = own["owner"].ge(0).to_numpy()
    t, cur = flows.loc[hit, "FLOW_START"].to_numpy(float), own.loc[hit, "pid"].to_numpy(np.int64)
    if links is not None and len(links):
        ex = pd.concat([ex, links], ignore_index=True).sort_values("t", kind="stable")
    chain = [cur]
    for _ in range(LEVELS):
        _, cur = C._last_exec(pd.DataFrame({"t": t, "pid": cur}), "pid", ex)
        chain.append(cur)
    P[hit] = np.array(chain).T
    return P


def main():
    import edr_context as C
    import edr_join as J
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(ANC, exist_ok=True)
    C.LAB_NET = "10.20.0."
    for run in sys.argv[1:]:
        ev = None
        for feed in ("span", "erspan"):
            p = f"ent/{run}/{feed}/lab_flows.csv"
            f = pd.read_csv(p, low_memory=False)
            if ev is None:
                t0, t1 = f["FLOW_START"].min() - 60, f["FLOW_START"].max() + 60
                conn, ex = C.load_edr(t0, t1)
                exits = C.ch(f"SELECT toUnixTimestamp64Milli(time)/1000 AS t, JSONExtractUInt(raw,'process','pid') AS pid "
                             f"FROM idslab.edr_events WHERE class_uid=1007 AND type_uid=100702 AND time BETWEEN "
                             f"toDateTime64({t0 - C.EXEC_LOOKBACK_S},3) AND toDateTime64({t1},3)").astype({"pid": np.int64})
                ev = conn, ex, exits
                links = repair_links(*load_shells(t0, t1)) if len(ex) else None
                print(f"{run} repaired links {0 if links is None else len(links)}", flush=True)
            P = owner_chains(f, *ev, J.port_map_for(p), links)
            x = encode(f, P)
            np.save(f"{OUT}/{run}_{feed}.npy", x)
            anc = np.full(len(f), -1, np.int8)      # as edr_anc_deep.py, on the repaired chains
            if (P[:, 0] >= 0).any():
                hit, c, found = P[:, 0] >= 0, conn.reset_index(drop=True), 0
                for lv in range(1, LEVELS + 1):
                    found = found | C._recent_conn(f["FLOW_START"].to_numpy(float)[hit], P[hit, lv], c, C.ANC_S)
                # the agent drops exec events under load: with an unknown parent, "no connected ancestor" is not known
                anc[hit] = np.where(found, 1, np.where(P[hit, 1] >= 0, 0, -1))
            np.save(f"{ANC}/{run}_{feed}.npy", anc)
            fam = f["Scenario"].ne("benign").to_numpy()
            has = (x[:, 0, :, 0] == 1).any(1)
            print(f"{run}/{feed} rows {len(f)} owner {(P[:, 0] >= 0).mean():.3f} (edr_seen {(f['edr_seen'] == 1).mean():.3f}) "
                  f"ancestor flows: attack {has[fam].mean() if fam.any() else 0:.3f} benign {has[~fam].mean():.3f}", flush=True)
            if fam.any():
                v = f["Scenario"].str.split("-", n=1).str[-1]
                print(" history", pd.Series(has).groupby(v).mean().round(2).to_dict(), flush=True)
                k = anc >= 0
                print(" anc==1 ", pd.Series(anc[k]).groupby(v[k].to_numpy()).mean().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
