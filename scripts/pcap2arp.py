"""
pcap2arp.py -- layer-2 behaviour records from a switch mirror (SPAN / ERSPAN) pcap: NetFlow has no ARP, so ARP
scanning, ARP spoofing / gratuitous-ARP impersonation and MAC flooding need their own records.

One row per (source MAC, WINDOW_S window) for every MAC that sent ARP in that window, plus one "segment" row
per window (mac = "*") with segment-wide counts. Columns:
  t0, mac, frames             frames sent by the MAC in the window (all ethertypes)
  arp_req, arp_rep            ARP requests / replies sent
  arp_garp                    gratuitous ARP (sender IP == target IP)
  arp_unsol                   replies for an IP nobody asked about in the previous UNSOL_S seconds
  arp_targets                 distinct target IPs asked (scan breadth)
  arp_claims                  distinct sender IPs this MAC announced
  arp_conflicts               ARP packets announcing an IP that the segment had bound to another MAC
                              (binding learned from earlier ARP, like a switch's DAI / arpwatch table)
  new_macs, src_macs          segment row only: MACs first seen in this window / distinct source MACs
Behaviour only: the MAC itself is kept for labelling and joining, never as a model input.

Labels: a host row is the step's name when its MAC belongs to one of the step's attacker IPs (enterprise lab
MAC scheme 02:20:00:00:00:<octet>) and the window overlaps the step; the segment row of a window that overlaps
an l2_attack step whose name contains "mac_flood" gets that step; everything else is benign.

Usage: python3 pcap2arp.py capture.pcap scenarios.csv out_arp.csv
"""

import csv
import socket
import sys
from collections import defaultdict

import dpkt

WINDOW_S, UNSOL_S = 10.0, 5.0


def ent_mac(ip):
    a = ip.split(".")
    return f"02:20:00:00:00:{int(a[3]):02x}" if ip.startswith("10.20.0.") else None


def mac_str(b):
    return ":".join(f"{x:02x}" for x in b)


def main(pcap, scen, out):
    steps = []
    with open(scen) as f:
        for r in csv.DictReader(f):
            if r.get("family") == "l2_attack":
                macs = {m for m in (ent_mac(ip) for ip in r["attacker_ips"].split()) if m}
                steps.append((r["name"], macs, float(r["start"]), float(r["end"])))

    rows = defaultdict(lambda: defaultdict(int))      # (win, mac) -> counters
    sets = defaultdict(lambda: defaultdict(set))
    seen_macs, binding, asked = set(), {}, {}
    seg = defaultdict(lambda: {"new": 0, "src": set()})
    with open(pcap, "rb") as fh:
        for ts, buf in dpkt.pcap.Reader(fh):
            try:
                eth = dpkt.ethernet.Ethernet(buf)
            except (dpkt.UnpackError, IndexError):
                continue
            w = int(ts // WINDOW_S)
            src = mac_str(eth.src)
            seg[w]["src"].add(src)
            if src not in seen_macs:
                seen_macs.add(src)
                seg[w]["new"] += 1
            if not isinstance(eth.data, dpkt.arp.ARP):
                if (w, src) in rows:
                    rows[(w, src)]["frames"] += 1
                continue
            a = eth.data
            r, s = rows[(w, src)], sets[(w, src)]
            r["frames"] += 1
            spa, tpa = socket.inet_ntoa(a.spa), socket.inet_ntoa(a.tpa)
            if a.op == dpkt.arp.ARP_OP_REQUEST:
                r["arp_req"] += 1
                s["targets"].add(tpa)
                asked[tpa] = ts
            elif a.op == dpkt.arp.ARP_OP_REPLY:
                r["arp_rep"] += 1
                if ts - asked.get(spa, -1e9) > UNSOL_S:
                    r["arp_unsol"] += 1
            if spa == tpa:
                r["arp_garp"] += 1
            if spa != "0.0.0.0":
                s["claims"].add(spa)
                sha = mac_str(a.sha)
                if spa in binding and binding[spa] != sha:
                    r["arp_conflicts"] += 1
                binding[spa] = sha

    cols = ["t0", "mac", "frames", "arp_req", "arp_rep", "arp_garp", "arp_unsol", "arp_targets", "arp_claims",
            "arp_conflicts", "new_macs", "src_macs", "Scenario"]
    with open(out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(cols)
        for w in sorted({k[0] for k in rows} | set(seg)):
            t0, t1 = w * WINDOW_S, (w + 1) * WINDOW_S
            for (ww, mac), r in sorted((k, v) for k, v in rows.items() if k[0] == w):
                lab = next((n for n, macs, a, b in steps if mac in macs and a < t1 and b > t0), "benign")
                s = sets[(ww, mac)]
                wr.writerow([t0, mac, r["frames"], r["arp_req"], r["arp_rep"], r["arp_garp"], r["arp_unsol"],
                             len(s["targets"]), len(s["claims"]), r["arp_conflicts"], "", "", lab])
            lab = next((n for n, _, a, b in steps if "mac_flood" in n and a < t1 and b > t0), "benign")
            wr.writerow([t0, "*", "", "", "", "", "", "", "", "", seg[w]["new"], len(seg[w]["src"]), lab])
    print(f"{out}: {len(rows)} host rows, {len(seg)} windows")


if __name__ == "__main__":
    main(*sys.argv[1:])
