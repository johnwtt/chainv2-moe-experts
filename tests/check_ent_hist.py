"""Checks encode() against a slow, literal version, and that a later flow never changes an earlier row."""
import numpy as np, pandas as pd
import ent_hist as H


def frame(n=400, seed=0):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"FLOW_START": 1.7e9 + np.sort(r.uniform(0, 1500, n)).round(3), "FLOW_DURATION_MILLISECONDS": r.integers(0, 90000, n),
        "IPV4_SRC_ADDR": r.choice(["h1", "h2", "h3"], n), "IPV4_DST_ADDR": r.choice(["d1", "d2", "d3", "d4"], n),
        "L4_DST_PORT": r.choice([22, 80, 443], n), "IN_BYTES": r.integers(0, 1 << 20, n), "OUT_BYTES": r.integers(0, 1 << 20, n),
        "PROTOCOL": r.choice([6, 17, 1], n)}).sample(frac=1, random_state=seed).reset_index(drop=True)


def chains(df, seed=0):
    r = np.random.default_rng(seed + 9)
    P = np.full((len(df), H.LEVELS + 1), -1, np.int64)
    host = df.IPV4_SRC_ADDR.str[1].astype(int).to_numpy()
    tool, leaf = r.integers(0, 5, len(df)), r.random(len(df))
    P[:, 0] = np.where(leaf < .3, host * 100 + 1, host * 100 + 10 + tool)
    kid = leaf >= .3
    P[kid, 1], P[kid, 2] = host[kid] * 100 + 50 + tool[kid] % 2, host[kid] * 100 + 1
    P[r.random(len(df)) < .1] = -1
    return P


def slow(df, P, i):
    t = df.FLOW_START.to_numpy(); d = df.FLOW_DURATION_MILLISECONDS.to_numpy() / 1000; b = lambda v: int(np.floor(np.log2(v + 1)))
    old = [j for j in range(len(df)) if t[j] < t[i] and t[i] - t[j] <= H.WINDOW]
    anc = set(P[i, 1:][P[i, 1:] >= 0])
    A = sorted([j for j in old if P[j, 0] in anc], key=lambda j: -t[j])[:H.N_ANC]
    host = sorted([j for j in range(len(df)) if t[j] < t[i] and df.IPV4_SRC_ADDR[j] == df.IPV4_SRC_ADDR[i]], key=lambda j: -t[j])[:H.N_RECENT]
    R = [j for j in host if t[i] - t[j] <= H.WINDOW and j not in A]
    def item(j, rel):
        done = t[j] + d[j] <= t[i] + d[i]
        return [rel, {6: 0, 17: 1}.get(df.PROTOCOL[j], 2), b(t[i] - t[j]), int(df.IPV4_DST_ADDR[j] == df.IPV4_DST_ADDR[i]),
                int(df.L4_DST_PORT[j] == df.L4_DST_PORT[i]), b(df.IN_BYTES[j]) if done else -1, b(df.OUT_BYTES[j]) if done else -1]
    def rel(j):
        if P[i, 0] >= 0 and P[i, 0] == P[j, 0]: return 2
        return 3 if set(P[i, 1:4][P[i, 1:4] >= 0]) & set(P[j][P[j] >= 0]) else 4
    return [item(j, 1) for j in A] + [item(j, rel(j)) for j in R]


for seed in range(3):
    df = frame(seed=seed); P = chains(df, seed); x = H.encode(df, P)
    for i in range(len(df)):
        got = [r for r in x[i, 0].tolist() if r[0]]
        assert got == slow(df, P, i), (seed, i, got, slow(df, P, i))
    cut = df.FLOW_START.sort_values().iloc[200]; k = (df.FLOW_START <= cut).to_numpy()
    y = H.encode(df[k].reset_index(drop=True), P[k])
    assert (y == x[k]).all(), "a later flow changed an earlier row"
    assert (H.encode(df)[:, 1] == x[:, 1]).all()
ids = H.register(x); a = H.history_text(ids[:5], [1, 0, 1, 0, 1]); print(a[0]); print(a[1])
assert H.history_text([-1], [1]) == [" hist none"]
print("OK")
# implant 10 -> sh 11 -> forked copy 12 (no exec, same command line) -> dig 13; a later shell reuses the command line
long = "sh -c head -c 6939 /dev/urandom | base32 | while read i; do dig $i; done"
sh = pd.DataFrame({"t": [2., 9.], "pid": [11, 20], "cmd": [long[:53]] * 2})
par = pd.DataFrame({"t": [2., 2.5, 3.], "ppid": [10, 11, 12], "cmd": ["/tmp/agent", long, long]})
assert H.repair_links(sh, par)[["pid", "ppid"]].values.tolist() == [[12, 11]]
print("LINK_OK")
