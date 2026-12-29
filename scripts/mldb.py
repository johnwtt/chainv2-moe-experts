"""
mldb.py -- ClickHouse database idslab_ml for model building, beside idslab.edr_events / idslab.netflow.

Tables
  flows          every labelled flow of every capture (<cap>/lab_flows.csv): the 44 NetFlow fields, labels,
                 family, sensor, EDR outbound (edr_*) and lateral (edr_in_*, edr_rem_anc) columns. One partition
                 per capture, so reloading a capture replaces it. Materialized helpers:
                   src_zone/dst_zone  internet | lan | oldlab | other (other = forged addresses, e.g. macof)
                   host_group, fold   run|source IP and cityHash64(host_group) % 5: a grouped split that keeps
                                      a host's flows (and the SPAN/ERSPAN copies of a flow) on one side
                   agent_epoch        EDR agent the flow was recorded with: pre_l2c (fork-exit gap, before
                                      2026-11-18T02:59Z), l2c (connect dedup gap, before 05:53:51Z), l2d
                 Missing EDR columns load as edr_seen 0 / -1, the ent_bert convention; captures.has_edr and
                 captures.has_lat tell "not matched" from "not computed".
  captures       one row per capture: run, feed, rows, attack rows, has_edr, has_lat, source file mtime
  scenarios      step windows of enterprise-lab runs (scenarios.csv)
  label_report   provenance relabelling per step (ent_label.py label_report.csv)
  l2_windows     L2 host-window / segment records (l2_context.py lab_l2.csv)
  experiments    ent_bert.py results: one row per (run tag, test set, family): recall, n, FAR, threshold, config
  invariance     counterfactual flip rate per (run tag, test set, attribute)
  shortcut_probe shortcut_guard.py nuisance probe per (audit, attribute)
  server_load    one row per minute from obs/load_sample.sh (cron): CPU, disk, memory, GPU, top I/O processes,
                 network outside (physical NICs) and inside docker (sum over containers)
  iface_load     per host interface per minute (phys, docker bridges, OVS incl. SPAN port, GRE/ERSPAN tunnels)
  container_load per container per minute: CPU, memory, network
Views
  v_family_mix   flows per (capture, family, src_zone, sensor): class balance and group_balance cells

Usage (on 10.0.12.30, from ~/idslab, IDSLAB_CH_PASSWORD set):
  python3 mldb.py init
  python3 mldb.py load-flows [capture dir ...]      default: every lab_flows.csv under ~/idslab except
                                                    edr_results/ and *.bak copies
  python3 mldb.py load-results [ent_bert json ...]  default: ent/results/*.json
  python3 mldb.py load-audit [shortcut_audit.json ...]
  python3 mldb.py summary
"""

import glob
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from io import StringIO

import numpy as np
import pandas as pd

DB = "idslab_ml"
ROOT = os.path.expanduser("~/idslab")
NETFLOW = ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES",
           "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
           "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
           "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN", "SRC_TO_DST_SECOND_BYTES",
           "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
           "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
           "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
           "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
           "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"]
FLOAT = {"SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT"}
EDR = ["edr_seen", "edr_anc_out", "edr_tree_hosts", "edr_par_spawn", "edr_self_conns", "edr_age"]
LAT = ["edr_in_seen", "edr_in_spawn", "edr_in_fanin", "edr_rem_anc"]
SEEN = {"edr_seen", "edr_in_seen"}
# TLS fingerprints carried by pcap2nf.py --tls; TLS_VERSION is numeric (u16), the rest are text. Added only when
# the CSV has them, so captures made without --tls keep the table defaults (TLS_VERSION 0, the rest '').
TLS = ["TLS_VERSION", "TLS_JA3", "TLS_JA3S", "TLS_JA4", "TLS_SNI", "TLS_ALPN"]
INT_AS_FLOAT = FLOAT | {"FLOW_START", "t0", "start", "end", "t_min", "t_max", "threshold", "far", "recall",
                        "edr_dropout", "flip_rate", "auc_attack", "auc_family_macro", "strength"}   # default 0 ("no event matched"); the other EDR columns default -1
T_L2C = datetime(2026, 11, 18, 2, 59, tzinfo=timezone.utc).timestamp()
T_L2D = datetime(2026, 11, 18, 5, 53, 51, tzinfo=timezone.utc).timestamp()


def ch(query, data=None):
    """Run one statement in idslab-clickhouse; data (str) is sent on stdin. Returns stdout."""
    pw = os.environ["IDSLAB_CH_PASSWORD"]
    r = subprocess.run(["docker", "exec", "-i", "idslab-clickhouse", "clickhouse-client", "-u", "idslab",
                        "--password", pw, "-q", query], input=data, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ClickHouse failed (exit {r.returncode}): {r.stderr.replace(pw, '[REDACTED]')[:2000]}")
    return r.stdout


def df(query):
    out = ch(query + " FORMAT TSVWithNames")
    return pd.read_csv(StringIO(out), sep="\t") if out.strip() else pd.DataFrame()


def insert(table, frame):
    if len(frame):
        # integer columns with gaps would be written as 1.0 by pandas: nullable Int64 writes 1 and an empty field
        # (-> column default); columns the table lacks (older CSV layouts) are skipped
        out = frame.copy()
        for c in out.columns:
            if out[c].dtype.kind == "f" and out[c].dropna().eq(out[c].dropna().round()).all() and c not in INT_AS_FLOAT:
                out[c] = out[c].round().astype("Int64")
        ch(f"INSERT INTO {DB}.{table} SETTINGS input_format_skip_unknown_fields = 1 FORMAT CSVWithNames",
           out.to_csv(index=False))


ZONE = ("multiIf(startsWith({c}, '203.0.113.'), 'internet', startsWith({c}, '10.20.0.'), 'lan', "
        "startsWith({c}, '172.30.'), 'oldlab', 'other')")


def init():
    nf = ",\n  ".join(f"`{c}` {'String' if c.startswith('IPV4') else 'Float64' if c in FLOAT else 'Int64'}"
                      for c in NETFLOW)
    ex = ",\n  ".join(f"`{c}` Int32 DEFAULT {0 if c in SEEN else -1}" for c in EDR + LAT)
    tls = ",\n  ".join(["`TLS_VERSION` Int32 DEFAULT 0"] + [f"`{c}` String DEFAULT ''" for c in TLS[1:]])
    stmts = [
        f"CREATE DATABASE IF NOT EXISTS {DB}",
        f"""CREATE TABLE IF NOT EXISTS {DB}.flows (
  capture LowCardinality(String), run LowCardinality(String), feed LowCardinality(String), row_id UInt32,
  {nf},
  FLOW_START Float64,
  Label Int8, Attack LowCardinality(String), Scenario LowCardinality(String), family LowCardinality(String),
  sensor LowCardinality(String) DEFAULT '',
  {ex},
  {tls},
  flow_time DateTime64(3, 'UTC') MATERIALIZED toDateTime64(FLOW_START, 3, 'UTC'),
  is_attack UInt8 MATERIALIZED family != 'benign',
  src_zone LowCardinality(String) MATERIALIZED {ZONE.format(c='IPV4_SRC_ADDR')},
  dst_zone LowCardinality(String) MATERIALIZED {ZONE.format(c='IPV4_DST_ADDR')},
  host_group String MATERIALIZED concat(run, '|', IPV4_SRC_ADDR),
  fold UInt8 MATERIALIZED cityHash64(concat(run, '|', IPV4_SRC_ADDR)) % 5,
  agent_epoch LowCardinality(String) MATERIALIZED
    multiIf(FLOW_START < {T_L2C}, 'pre_l2c', FLOW_START < {T_L2D}, 'l2c', 'l2d')
) ENGINE = MergeTree PARTITION BY capture ORDER BY (capture, FLOW_START, row_id)
SETTINGS index_granularity = 8192""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.captures (
  capture String, run String, feed String, path String, rows UInt64, attack_rows UInt64, families Array(String),
  has_edr UInt8, has_lat UInt8, t_min Float64, t_max Float64, file_mtime DateTime, loaded_at DateTime DEFAULT now()
) ENGINE = ReplacingMergeTree(loaded_at) ORDER BY capture""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.scenarios (
  run String, name String, attack_label String, attacker_ips String, start Float64, `end` Float64,
  family LowCardinality(String), root String
) ENGINE = MergeTree PARTITION BY run ORDER BY (run, start)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.label_report (
  capture String, step String, tree_pids Int32, ip_window Int32, promoted Int32, demoted Int32,
  unknown_kept Int32, final Int32, forged Int32 DEFAULT 0
) ENGINE = MergeTree PARTITION BY capture ORDER BY (capture, step)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.l2_windows (
  capture String, host String, t0 Float64, frames Int32, arp_req Int32, arp_rep Int32, arp_garp Int32,
  arp_unsol Int32, arp_targets Int32, arp_claims Int32, arp_conflicts Int32, Scenario LowCardinality(String),
  edr_rawsock Int32, edr_promisc Int32, edr_neigh Int32, edr_neigh_gw Int32, edr_neigh_ips Int32,
  new_macs Int32, src_macs Int32, family LowCardinality(String)
) ENGINE = MergeTree PARTITION BY capture ORDER BY (capture, t0, host)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.experiments (
  source String, tag String, seed Int32, train Array(String), test_set String, model LowCardinality(String),
  long_ctx UInt8, mitigate UInt8, edr_dropout Float32, left_out String, train_rows UInt32, threshold Float64,
  far Float64, n_test UInt32, family LowCardinality(String), n UInt32, recall Float64,
  confusion String, loaded_at DateTime DEFAULT now()
) ENGINE = ReplacingMergeTree(loaded_at) ORDER BY (source, tag, test_set, family)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.invariance (
  source String, tag String, test_set String, attr LowCardinality(String), flip_rate Float64, grade String,
  recall_delta String, loaded_at DateTime DEFAULT now()
) ENGINE = ReplacingMergeTree(loaded_at) ORDER BY (source, tag, test_set, attr)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.shortcut_probe (
  audit String, captures Array(String), flows UInt64, verdict String, attr LowCardinality(String),
  auc_attack Float64, auc_family_macro Float64, strength Float64, grade String, in_text String,
  auc_by_family String, loaded_at DateTime DEFAULT now()
) ENGINE = ReplacingMergeTree(loaded_at) ORDER BY (audit, attr)""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.server_load (
  ts DateTime('UTC'), load1 Float32, load5 Float32, load15 Float32, cpu_busy Float32, disk_util Float32,
  read_mb_s Float32, write_mb_s Float32, mem_used_gb Float32, root_free_gb Float32, gpu_util Float32,
  gpu_mem_mb Float32, top_io String, net_rx_mb_s Float32, net_tx_mb_s Float32, docker_rx_mb_s Float32,
  docker_tx_mb_s Float32, docker_cpu_pct Float32, docker_mem_gb Float32, containers UInt16
) ENGINE = MergeTree ORDER BY ts TTL ts + INTERVAL 90 DAY""",
        # existing flows/captures tables predate the TLS columns: add them in place (new DB gets them above)
        *[f"ALTER TABLE {DB}.flows ADD COLUMN IF NOT EXISTS {c}" for c in (
            "TLS_VERSION Int32 DEFAULT 0", "TLS_JA3 String DEFAULT ''", "TLS_JA3S String DEFAULT ''",
            "TLS_JA4 String DEFAULT ''", "TLS_SNI String DEFAULT ''", "TLS_ALPN String DEFAULT ''")],
        f"ALTER TABLE {DB}.captures ADD COLUMN IF NOT EXISTS has_tls UInt8 DEFAULT 0",
        *[f"ALTER TABLE {DB}.server_load ADD COLUMN IF NOT EXISTS {c}" for c in (
            "net_rx_mb_s Float32", "net_tx_mb_s Float32", "docker_rx_mb_s Float32", "docker_tx_mb_s Float32",
            "docker_cpu_pct Float32", "docker_mem_gb Float32", "containers UInt16")],
        f"""CREATE TABLE IF NOT EXISTS {DB}.iface_load (
  ts DateTime('UTC'), iface LowCardinality(String), kind LowCardinality(String), rx_mb_s Float32, tx_mb_s Float32,
  rx_pps Float32, tx_pps Float32, rx_drop_s Float32, tx_drop_s Float32
) ENGINE = MergeTree ORDER BY (ts, iface) TTL ts + INTERVAL 90 DAY""",
        f"""CREATE TABLE IF NOT EXISTS {DB}.container_load (
  ts DateTime('UTC'), container LowCardinality(String), cpu_pct Float32, mem_mb Float32, rx_mb_s Float32,
  tx_mb_s Float32, rx_pps Float32, tx_pps Float32
) ENGINE = MergeTree ORDER BY (ts, container) TTL ts + INTERVAL 90 DAY""",
        f"""CREATE VIEW IF NOT EXISTS {DB}.v_family_mix AS
SELECT capture, run, feed, family, src_zone, sensor, agent_epoch, count() AS flows, uniqExact(host_group) AS hosts
FROM {DB}.flows GROUP BY capture, run, feed, family, src_zone, sensor, agent_epoch""",
    ]
    for s in stmts:
        ch(s)
    print(f"{DB}: schema ready")


def capture_id(path):
    """ent/entA/span -> (ent/entA/span, ent/entA, span); capR9 -> (capR9, capR9, '')."""
    rel = os.path.relpath(path, ROOT).rstrip("/")
    head, last = os.path.split(rel)
    return (rel, head, last) if last in ("span", "erspan") else (rel, rel, "")


# Scenario names of older captures that attack_families.SCENARIO_FAMILY (frozen taxonomy, owned by Chain-v2)
# does not list. Used only at load time; never overrides a frozen entry. 'dos' is outside the frozen taxonomy.
LEGACY_FAMILY = {
    "bf_ftp": "brute_force", "bf_ssh": "brute_force", "T1110.001-5_ftp_brute": "brute_force",
    "scan_syn": "recon_scan", "scan_version": "recon_scan", "T1595.003-1_web_wordlist": "recon_scan",
    "sqli": "exploitation", "xss": "exploitation",
    "dos_synflood": "dos", "dos_slowhttp": "dos", "ddos_http": "dos",
    "T1048-4_dns_exfil_x200": "exfiltration", "T1048.003-8_http_exfil": "exfiltration",
    "T1048.002-2_https_post": "exfiltration", "T1567.004-2_webhook_exfil": "exfiltration",
    "T1568.002-1_dga_dns": "c2_tasking_beacon", "T1102.002-1_c2_bidir": "c2_tasking_beacon",
    "CALDERA_C2_beacon": "c2_tasking_beacon", "CALDERA_C2_only": "c2_tasking_beacon",
}


def families(cap_dir, run_dir):
    from attack_families import SCENARIO_FAMILY
    fam = {**LEGACY_FAMILY, **SCENARIO_FAMILY}
    sc = os.path.join(run_dir, "scenarios.csv")
    if os.path.exists(sc):
        s = pd.read_csv(sc)
        if "family" in s:
            fam.update(dict(zip(s["name"], s["family"])))
    return fam


def load_capture(path):
    path = os.path.abspath(path)
    cap, run, feed = capture_id(path)
    f = os.path.join(path, "lab_flows.csv")
    d = pd.read_csv(f, low_memory=False)
    if not len(d) or "Scenario" not in d:
        print(f"skip {cap}: {len(d)} rows")
        return
    run_dir = os.path.join(ROOT, run)
    fam = families(path, run_dir)
    out = pd.DataFrame({"capture": cap, "run": run, "feed": feed, "row_id": np.arange(len(d), dtype=np.uint32)})
    for c in NETFLOW:
        v = pd.to_numeric(d[c], errors="coerce") if not c.startswith("IPV4") else d[c].astype(str)
        out[c] = v if c.startswith("IPV4") or c in FLOAT else v.fillna(0).round().astype(np.int64)
    out["FLOW_START"] = pd.to_numeric(d["FLOW_START"], errors="coerce")
    out["Label"] = pd.to_numeric(d.get("Label", (d["Scenario"] != "benign").astype(int)), errors="coerce").fillna(0).astype(int)
    out["Attack"] = d.get("Attack", d["Scenario"]).astype(str)
    out["Scenario"] = d["Scenario"].astype(str)
    out["family"] = d["Scenario"].map(fam).fillna("unknown")
    if "sensor" in d:
        out["sensor"] = d["sensor"].astype(str)
    has_edr, has_lat = all(c in d for c in EDR), all(c in d for c in LAT)
    for c in (EDR if has_edr else []) + (LAT if has_lat else []):
        out[c] = pd.to_numeric(d[c], errors="coerce").fillna(0 if c in SEEN else -1).astype(np.int64)
    has_tls = all(c in d for c in TLS)
    if has_tls:
        out["TLS_VERSION"] = pd.to_numeric(d["TLS_VERSION"], errors="coerce").fillna(0).round().astype(np.int64)
        for c in TLS[1:]:
            out[c] = d[c].fillna("").astype(str)
    out = out[out["FLOW_START"].notna()]
    ch(f"ALTER TABLE {DB}.flows DROP PARTITION '{cap}'")
    for s in range(0, len(out), 500_000):
        insert("flows", out.iloc[s:s + 500_000])
    insert("captures", pd.DataFrame([{
        "capture": cap, "run": run, "feed": feed, "path": f, "rows": len(out),
        "attack_rows": int((out["family"] != "benign").sum()),
        "families": str(sorted(out["family"].unique().tolist())).replace('"', "'"),
        "has_edr": int(has_edr), "has_lat": int(has_lat), "has_tls": int(has_tls),
        "t_min": float(out["FLOW_START"].min()),
        "t_max": float(out["FLOW_START"].max()),
        "file_mtime": datetime.fromtimestamp(os.path.getmtime(f), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}]))
    unknown = sorted(set(out.loc[out["family"] == "unknown", "Scenario"]))
    if unknown:
        print(f"  {cap}: scenarios without a family: {unknown}")
    # per-capture extras
    l2 = os.path.join(path, "lab_l2.csv")
    if os.path.exists(l2):
        ch(f"ALTER TABLE {DB}.l2_windows DROP PARTITION '{cap}'")
        x = pd.read_csv(l2)
        x.insert(0, "capture", cap)
        x["host"] = x["host"].astype(str)
        insert("l2_windows", x)
    rep = os.path.join(path, "label_report.csv")
    if os.path.exists(rep):
        ch(f"ALTER TABLE {DB}.label_report DROP PARTITION '{cap}'")
        x = pd.read_csv(rep)
        x.insert(0, "capture", cap)
        insert("label_report", x)
    sc = os.path.join(run_dir, "scenarios.csv")
    if feed in ("span", "") and os.path.exists(sc):
        ch(f"ALTER TABLE {DB}.scenarios DROP PARTITION '{run}'")
        x = pd.read_csv(sc)
        x.insert(0, "run", run)
        x["root"] = x["root"].astype(str) if "root" in x else ""
        insert("scenarios", x)
    print(f"{cap}: {len(out)} flows ({int((out['family'] != 'benign').sum())} attack), edr={int(has_edr)} lat={int(has_lat)}")


SKIP_DIRS = {"clickhouse", "edr-log", "edr-log-catalog", "edr_results", "vector-data", "venv", ".git", "node_modules",
             "__pycache__"}   # data stores with millions of files; never hold lab captures


def find_files(name):
    """Paths of every file called name under ROOT, pruning SKIP_DIRS (a recursive glob walks ClickHouse's data)."""
    out = []
    for d, dirs, files in os.walk(ROOT):
        dirs[:] = [x for x in dirs if x not in SKIP_DIRS]
        if name in files:
            out.append(os.path.join(d, name))
    return sorted(out)


def all_captures():
    return [os.path.dirname(f) for f in find_files("lab_flows.csv")]


def load_results(paths):
    rows, inv = [], []
    for p in paths:
        r = json.load(open(p))
        a = r.get("args", {})
        src = os.path.relpath(os.path.abspath(p), ROOT)
        for run in r.get("runs", []):
            tag = run["tag"]
            left = tag.split("_without_", 1)[1] if "_without_" in tag else ""
            for e in run["results"]:
                for fam, v in e["recall"].items():
                    rows.append({"source": src, "tag": tag, "seed": a.get("seed", 0), "train": str(a.get("train", [])).replace('"', "'"),
                                 "test_set": e["set"], "model": "ent_bert", "long_ctx": int(bool(a.get("long"))),
                                 "mitigate": int(bool(a.get("mitigate"))), "edr_dropout": a.get("edr_dropout", 0.0) or 0.0,
                                 "left_out": left, "train_rows": run.get("train_rows", 0), "threshold": run.get("threshold", 0.0),
                                 "far": e["far"], "n_test": e["n"], "family": fam, "n": v["n"], "recall": v["recall"],
                                 "confusion": json.dumps(e.get("confusion", {}).get(fam, {}))})
                for attr, v in e.get("invariance", {}).items():
                    inv.append({"source": src, "tag": tag, "test_set": e["set"], "attr": attr, "flip_rate": v["flip_rate"],
                                "grade": v.get("grade", ""), "recall_delta": json.dumps(v.get("recall_delta", {}))})
    insert("experiments", pd.DataFrame(rows))
    insert("invariance", pd.DataFrame(inv))
    print(f"experiments: {len(rows)} rows, invariance: {len(inv)} rows from {len(paths)} files")


def load_audit(paths):
    rows = []
    for p in paths:
        a = json.load(open(p))
        key = os.path.relpath(os.path.abspath(p), ROOT) + "@" + datetime.fromtimestamp(
            os.path.getmtime(p), timezone.utc).strftime("%Y%m%dT%H%M%S")
        for attr, v in a["probe"].items():
            rows.append({"audit": key, "captures": str(a["captures"]).replace('"', "'"), "flows": a["flows"],
                         "verdict": a["verdict"], "attr": attr, "auc_attack": v["auc_attack"],
                         "auc_family_macro": v["auc_family_macro"], "strength": v["strength"], "grade": v["grade"],
                         "in_text": v.get("in_text", ""), "auc_by_family": json.dumps(v.get("auc_by_family", {}))})
    insert("shortcut_probe", pd.DataFrame(rows).fillna({"auc_attack": float("nan"), "auc_family_macro": float("nan")}))
    print(f"shortcut_probe: {len(rows)} rows")


def summary():
    print(df(f"""SELECT table, formatReadableSize(sum(bytes_on_disk)) disk, sum(rows) rows
                 FROM system.parts WHERE active AND database = '{DB}' GROUP BY table ORDER BY table""").to_string(index=False))
    print(df(f"""SELECT family, agent_epoch, count() flows, uniqExact(capture) captures FROM {DB}.flows
                 GROUP BY family, agent_epoch ORDER BY family, agent_epoch""").to_string(index=False))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "init":
        init()
    elif cmd == "load-flows":
        for c in args or all_captures():
            try:
                load_capture(c)
            except Exception as e:   # one bad capture must not stop the rest
                print(f"FAILED {c}: {e}")
    elif cmd == "load-results":
        load_results(args or sorted(glob.glob(os.path.join(ROOT, "ent/results/*.json"))))
    elif cmd == "load-audit":
        load_audit(args or find_files("shortcut_audit.json"))
    elif cmd == "summary":
        summary()
    else:
        sys.exit(__doc__)
