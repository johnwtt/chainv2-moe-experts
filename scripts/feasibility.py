"""
feasibility.py -- what an attacking host can really send: the protocol-aware projection used by every
evasion test (cf_ids.py with Counterfit, cf_discrete.py with exhaustive search).

project(adv, orig, idx) maps a modified flow (raw units, columns = idx) back to a sendable flow:
fields the attacker cannot set are restored, integers and ranges enforced, ports only for TCP/UDP,
window only for TCP, DNS id only for DNS, every added packet >= 40 bytes (TCP) / 28 bytes (other),
the packet-size histogram and longest packet updated for the added packets, and host-context counts
may only go down (sending slower), never below 1. max_slowdown=d bounds that: the attacker sends at most d
times slower, so a count cannot drop below ceil(original / d).
"""

import numpy as np

from flow_context import CTX_COLS

# fields the attacker cannot set at all: protocol semantics and everything the server produces
FIXED = ["L4_DST_PORT", "PROTOCOL", "OUT_BYTES", "OUT_PKTS", "SERVER_TCP_FLAGS", "TCP_WIN_MAX_OUT",
         "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS", "ICMP_TYPE", "ICMP_IPV4_TYPE",
         "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE", "TCP_FLAGS", "CLIENT_TCP_FLAGS"]


def project(adv, orig, idx, max_slowdown=None):
    """Make a (raw-unit) flow sendable: restore fields the attacker cannot set, integers, ranges,
    never fewer bytes/packets than the original attack, consistent sizes."""
    x = np.round(adv.copy())
    for f in FIXED:
        x[..., idx[f]] = orig[..., idx[f]]
    for f in ["IN_BYTES", "IN_PKTS"]:
        x[..., idx[f]] = np.maximum(x[..., idx[f]], orig[..., idx[f]])
    # protocol-aware: only TCP/UDP have ports, only TCP has a window, only DNS queries have a query id
    proto = orig[..., idx["PROTOCOL"]]
    tcp, udp = proto == 6, proto == 17
    dns = udp & (orig[..., idx["L4_DST_PORT"]] == 53)
    x[..., idx["L4_SRC_PORT"]] = np.where(tcp | udp, np.clip(x[..., idx["L4_SRC_PORT"]], 1024, 65535), orig[..., idx["L4_SRC_PORT"]])
    x[..., idx["TCP_WIN_MAX_IN"]] = np.where(tcp, np.clip(x[..., idx["TCP_WIN_MAX_IN"]], 1, 65535), orig[..., idx["TCP_WIN_MAX_IN"]])
    x[..., idx["DNS_QUERY_ID"]] = np.where(dns, np.clip(x[..., idx["DNS_QUERY_ID"]], 0, 65535), orig[..., idx["DNS_QUERY_ID"]])
    x[..., idx["MIN_TTL"]] = np.clip(x[..., idx["MIN_TTL"]], 1, 255)
    x[..., idx["MAX_TTL"]] = np.clip(np.maximum(x[..., idx["MAX_TTL"]], x[..., idx["MIN_TTL"]]), 1, 255)
    # every added packet is a real IP packet: >= 40 bytes for TCP (IP + TCP headers), >= 28 otherwise
    min_pkt = np.where(tcp, 40, 28)
    extra = x[..., idx["IN_PKTS"]] - orig[..., idx["IN_PKTS"]]
    x[..., idx["IN_BYTES"]] = np.clip(x[..., idx["IN_BYTES"]], orig[..., idx["IN_BYTES"]] + min_pkt * extra,
                                      np.maximum(1514 * x[..., idx["IN_PKTS"]], orig[..., idx["IN_BYTES"]]))
    # extra client packets/bytes also show up in the packet-size histogram and the longest packet
    extra_pk = x[..., idx["IN_PKTS"]] - orig[..., idx["IN_PKTS"]]
    extra_b = x[..., idx["IN_BYTES"]] - orig[..., idx["IN_BYTES"]]
    avg = np.where(extra_pk > 0, extra_b / np.maximum(extra_pk, 1), 0)
    for lo, hi, f in [(0, 128, "NUM_PKTS_UP_TO_128_BYTES"), (128, 256, "NUM_PKTS_128_TO_256_BYTES"),
                      (256, 512, "NUM_PKTS_256_TO_512_BYTES"), (512, 1024, "NUM_PKTS_512_TO_1024_BYTES"),
                      (1024, 1e9, "NUM_PKTS_1024_TO_1514_BYTES")]:
        x[..., idx[f]] = orig[..., idx[f]] + np.where((avg > lo) & (avg <= hi), extra_pk, 0)
    x[..., idx["LONGEST_FLOW_PKT"]] = np.maximum(orig[..., idx["LONGEST_FLOW_PKT"]], np.where(extra_pk > 0, np.ceil(avg), 0))
    x[..., idx["MAX_IP_PKT_LEN"]] = np.maximum(orig[..., idx["MAX_IP_PKT_LEN"]], np.where(extra_pk > 0, np.ceil(avg), 0))
    for f in ["MIN_IP_PKT_LEN", "SHORTEST_FLOW_PKT", "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS"]:
        x[..., idx[f]] = orig[..., idx[f]]
    for f in CTX_COLS:
        o = orig[..., idx[f]]
        lo = 1 if max_slowdown is None else np.maximum(1, np.ceil(o / max_slowdown))
        x[..., idx[f]] = np.clip(x[..., idx[f]], lo, o)
    return x
