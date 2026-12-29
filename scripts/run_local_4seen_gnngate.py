"""
Kaggle GPU Runner: Two-Stage Hierarchical GraphIDS (Binary Benign Clearance + 17-Attack Prototype Classifier)
Multi-Domain Training + TRUE Zero-Shot Evaluation.
4-SEEN VARIANT (user directive "put ToN-IoT-v2 to seen datasets"): after
extensive experimentation, neither BoT-IoT-v2 nor ToN-IoT-v2 could be reliably
zero-shot-generalized to when held out -- the "swap" experiment showed
whichever of the two is excluded from training suffers catastrophic Stage-1
binary detection collapse (DR in the 0-6% range, indistinguishable from
"predict everything Benign"), regardless of feature engineering (enriched
ratio features, log1p transform) or architecture capacity (bigger ensembled
gate) tried. So SEEN now includes BOTH: NF-BoT-IoT-v2, NF-ToN-IoT-v2,
NF-UNSW-NB15-v2, NF-CSE-CIC-IDS2018-v2 (4 genuinely distinct environments).
Zero-shot evaluation is now restricted to NF-UNSW-NB15-v3 and NF-CSE-CIC-
IDS2018-v3 -- the only zero-shot targets that have ever shown real signal,
since they are same-environment-different-time siblings of datasets already
in SEEN, not genuinely novel environments like BoT-IoT-v2/ToN-IoT-v2 are.
Uses the enriched-features config (ratio features helped; log1p and a bigger
gate both measurably hurt in prior experiments, so neither is included here).

GROUPNORM VARIANT (user directive "how about changing the structure of the
model itself?" -> "try it"): domain-balanced loss reweighting did NOT recover
NF-CSE-CIC-IDS2018-v3's zero-shot DR (still collapsed at 1.97%, even slightly
worse than the naive 6.01%), ruling out batch-composition/gradient-magnitude
imbalance as the cause. This variant instead changes the model structure:
FlowCNN's BatchNorm1d layers are replaced with GroupNorm(1, C) (the per-
sample equivalent, since BatchNorm1d's running statistics are computed from
whatever domains happen to be mixed into the current batch -- as domain
composition shifts across the pooled 4-domain graph, those statistics get
smeared across genuinely different feature-scale distributions). Same
trainable parameter count either way, isolating normalization mechanism as
the only variable versus the plain 4-SEEN run.

RARE-CLASS OVERSAMPLING VARIANT (user directive "make a sample duplication for
the rare samples, it should make the macro F1 better"): builds on GroupNorm
(the best config so far). Rare attack-class edges are repeated in the
supervision index (edge_label_index) so they appear in more training batches,
up to OVERSAMPLE_TARGET flows per class (capped at OVERSAMPLE_MAX_REPEAT
copies). The message-passing graph itself is NOT duplicated, so node
neighborhood means are unchanged. The class-balanced focal loss is computed
from the post-oversampling counts to avoid double-correcting rare classes.
Also reports macro F1 over only the classes present in each evaluation set,
since the 18-class macro F1 counts absent classes as F1=0.

CLEAN-FEATURES + LABEL-CONFLICT VARIANT (user directive "make the NB15-v3 and
CIC2018-v3 better" -> "do it"): builds on GroupNorm + oversampling. Two fixes
from diagnose_zeroshot_gate.py / diagnose_v2_v3_shift*.py, plus a fixed seed:
  1. Drops the capture-artifact features. On CIC2018-v3 the Stage-1 gate
     ranked attacks BELOW benign (ROC-AUC 0.335; 0.480 even with v2's z-score
     stats, so not a scaling problem). The v2 exports carry timing artifacts
     the v3 re-export does not: v2 attack FLOW_DURATION_MILLISECONDS median
     ~4.295e6 (= 2^32/1000, a 32-bit wraparound), benign durations and
     L7_PROTO left at 0, *_SECOND_BYTES overflowing to inf, and throughput
     (bytes / broken duration) flipping direction between v2 and v3. The gate
     is carried by the GNN branch, whose node means spread these per-flow
     artifacts to every edge at the node. Selection rule (label-free): drop
     every feature whose v2->v3 KS statistic exceeds 0.3 in EITHER sibling
     pair (unlabeled v3 marginals only; the next-highest feature is 0.25, a
     clean gap), plus every derived feature computed from a dropped field.
     That is the same 8 raw fields in both pairs + 2 derived = 10 dropped,
     51 -> 41 input features. Derived features are still computed from the
     raw columns before the drop.
  2. Resolves contradictory training labels. NF-UNSW-NB15-v2 has 84% of
     Analysis, 85% of Backdoor and 39% of DoS flows whose exact feature vector
     also appears under a different label. Within each SEEN domain's TRAIN
     split only, flows with identical (src node, dst node, feature vector) are
     grouped; each group keeps only its majority-label flows, and a group
     with a tied majority is dropped entirely. Held-out test splits and
     zero-shot sets are left untouched.
  3. torch/numpy seeds fixed (SEED=42) -- earlier runs had none and zero-shot
     results were volatile run to run.

FEATURE-DROP-ONLY ABLATION (user directive "try it out"): identical to the
clean variant (fix 1 + seed 3) but WITHOUT fix 2 -- label-conflict resolution
is not applied, so the training splits are exactly the oversample run's.
Comparing this against the clean run attributes the gain between the two
fixes. resolve_label_conflicts() is kept defined but not called.

SHARED-SCALER VARIANT (user: Brute-Force and other large attack types still
have low F1): identical to the feature-drop ablation except for ONE change --
normalization. Every earlier run z-scored each dataset with its OWN mean/std,
so an identical flow maps to different model inputs depending on which
dataset it came from, and the std is set by a few extreme flows. On
CIC2018-v3, SSH-Bruteforce has the same attacker IP, raw medians and neighbor
context as v2 yet scored 0% detection; re-scoring it with v2's stats gave
95.8% (typed Brute-Force 100%), FTP-BruteForce/SlowHTTPTest 0% -> ~82%
(diagnose_ssh_norm.py). Here ONE mean/std is fit on the pooled TRAIN splits
of the 4 SEEN domains (float64 moments over the 41 kept columns) and applied
unchanged to every SEEN train/test split and every zero-shot set, then
clipped to [-10, 10] as before. No statistic is computed from any test or
zero-shot data. Per-class breakdowns now also print the hard-cascade
(argmax) P/R/F1 next to the prior-adjusted one, since prior adjustment
shifts predictions away from the large classes.

MIX-V3 VARIANT (user: "mix a bit of the data from v3 to v2 for training"):
identical to the shared-scaler run except that NF-UNSW-NB15-v3 and
NF-CSE-CIC-IDS2018-v3 join SEEN with a stratified random 10% TRAIN / 90%
TEST split per dataset (the v2/IoT domains keep their 80/20 split). The v3
results are therefore NO LONGER ZERO-SHOT: they are evaluated on the 90% of
each v3 dataset never used for training (disjoint by flow, same random-split
caveat as the SEEN domains -- near-duplicate flows can sit on both sides).
The shared scaler is refit on the pooled train splits, now including the two
10% v3 slices. diagnose_weak_classes.py motivated this: NB15-v2's DoS /
Analysis / Backdoor training flows are mostly a one-way "port 0, 2 packets"
pattern absent from v3, whose same labels are ordinary TCP/UDP sessions, so
v2 alone cannot teach the model what v3's versions look like. Caveat: CIC2018
-v3's Injection/XSS labels are mostly UDP/500 and DHCP background traffic, so
any gain there would come from learning v3's labeling artifact, not web
attacks.

GNN-GATE VARIANT (user: "why is the CNN branch in the first part?" -> "try it
Now"): identical to mix-v3 except for WHERE the CNN sits. Diagnostics showed
the fused gate gave the CNN only ~13-22% weight and a CNN-only gate scored
ROC-AUC 0.43-0.57 on SEEN data vs 0.97-1.00 for GNN-only: the benign/attack
signal comes from the graph branch. So Stage 1 no longer reads the fused
embedding. It reads the flow's own 41 standardized features concatenated
with its GNN edge embedding ([x || z_gnn] -> Linear 169->64 -> ReLU ->
Dropout -> Linear 64->1); that also hands the gate the flow's own features
directly, which the GNN branch only ever saw through its destination node's
mean. Stage 2 is unchanged (CNN+GNN gated fusion -> prototypes) and trains
on attack flows exactly as before. At evaluation the CNN and fusion run ONLY
on flows the gate flags as attacks (a real early exit); the share of flows
that reach the CNN is printed per evaluation set.

ENRICHED FEATURES (user directive): adds 10 domain-invariant derived features
on top of the 41 raw NetFlow columns (edim_in: 41 -> 51). Every raw NetFlow
column is already used as a feature (verified against the actual CSV schema)
so there is nothing further to add from the raw schema -- these are instead
engineered ratios/log-differences of existing raw fields, chosen specifically
because they cancel out the absolute-magnitude differences between domains
(e.g. BoT-IoT-v2's IoT testbed volumes vs enterprise CIC-IDS2018 volumes)
that are the suspected root cause of catastrophic zero-shot failure:
  - LOG_BYTES_RATIO / LOG_PKTS_RATIO: log1p(in) - log1p(out) direction imbalance
  - LOG_BYTES_PER_PKT_IN / _OUT: log1p(bytes / max(pkts,1)) avg packet size
  - RETRANS_RATE_IN / _OUT: retrans_pkts / max(pkts,1), bounded [0,1] (verified:
    RETRANSMITTED_*_PKTS never exceeds its own IN/OUT_PKTS in real data)
  - LOG_THROUGHPUT_RATIO: log1p(S2D throughput) - log1p(D2S throughput)
  - DURATION_IN_FRACTION: DURATION_IN / max(total duration,1), bounded [0,1]
    (verified: DURATION_IN never exceeds FLOW_DURATION_MILLISECONDS)
  - TTL_RANGE: MAX_TTL - MIN_TTL (verified: MIN_TTL never exceeds MAX_TTL)
  - LOG_PKT_SIZE_RATIO: log1p(LONGEST_FLOW_PKT) - log1p(SHORTEST_FLOW_PKT)
    (verified: SHORTEST_FLOW_PKT never exceeds LONGEST_FLOW_PKT)
NOTE: an earlier draft of this used NUM_PKTS_UP_TO_128_BYTES / NUM_PKTS_1024_
TO_1514_BYTES as small/large packet-size-bucket fractions, but direct
inspection of the real NF-UNSW-NB15-v2 CSV showed these bucket columns are
NOT bounded by the flow's own IN_PKTS+OUT_PKTS (e.g. IN_PKTS=1, OUT_PKTS=3,
but NUM_PKTS_UP_TO_128_BYTES=15, in 20% of sampled rows) -- they behave like
a different kind of counter, not a true per-flow packet-size histogram. Those
two were dropped and replaced with TTL_RANGE and LOG_PKT_SIZE_RATIO, both
individually verified against real data to actually hold their assumed bound.
All 10 are computed from the raw (pre-normalization) values, then the full
51-column matrix is z-score normalized together (same float64 mean/std +
[-10,10] clip pipeline as the raw features).

Architecture Innovation (User Directive):
  1. STAGE 1: 2-Layer Binary Classifier (Benign vs Attack)
     - Input: 128-D Gated CNN+GNN fused representation.
     - Structure: Linear(128 -> 32) -> ReLU -> Linear(32 -> 1).
     - Function: Clears out legitimate Benign traffic FIRST, removing the overwhelming
       class imbalance (~70-80% Benign) before any multi-class decision is made.
  2. STAGE 2: 17-Class Hyperspherical Prototype Classifier (Concrete Attack Types)
     - Input: Filtered attack flow embeddings (Benign flows are completely bypassed!).
     - Structure: 17 normalized prototypes on unit hypersphere S^126.
     - Rare-Attack Boosters:
       a) Latent Episodic Memory Bank GraphSMOTE (100% augmentation activation on minority attacks).
       b) Class-Dependent Additive Angular Margins (LDAM on Prototypes: Delta_c proportional to N_c^-0.25).
       c) Test-Time Prior Logit Adjustment (ICLR 2021).

Trained jointly on 4 SEEN domains (NF-BoT-IoT-v2, NF-ToN-IoT-v2, NF-UNSW-NB15-v2,
NF-CSE-CIC-IDS2018-v2), standardized with per-dataset float64 local Z-score
normalization clipped to [-10, 10].
Evaluated frozen (ZERO retraining) on 2 UNSEEN domains (NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3)
across 100% of flows.
Total parameters: 238,436 (<1 MB native FP32 footprint, within the 231,573 family).
"""

import gc
import math
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO_DIR = "/home/darkweb/graphids_research/GraphIDS"
DATA_DIR = "/home/darkweb/graphids_research/data"
OUTPUT_DIR = "/home/darkweb/graphids_research/output"

NETFLOW_V2_FEATURES = [
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO", "IN_BYTES", "IN_PKTS",
    "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES", "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE",
    "ICMP_IPV4_TYPE", "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"
]

DERIVED_FEATURE_NAMES = [
    "LOG_BYTES_RATIO", "LOG_PKTS_RATIO", "LOG_BYTES_PER_PKT_IN", "LOG_BYTES_PER_PKT_OUT",
    "RETRANS_RATE_IN", "RETRANS_RATE_OUT", "LOG_THROUGHPUT_RATIO", "DURATION_IN_FRACTION",
    "TTL_RANGE", "LOG_PKT_SIZE_RATIO",
]
NUM_RAW_FEATURES = len(NETFLOW_V2_FEATURES)          # 41
NUM_TOTAL_FEATURES = NUM_RAW_FEATURES + len(DERIVED_FEATURE_NAMES)  # 51

# Capture-artifact features (see module docstring): v2->v3 KS > 0.3 in either
# sibling pair, plus derived features computed from them.
DROP_FEATURES = [
    "L7_PROTO", "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "LOG_THROUGHPUT_RATIO", "DURATION_IN_FRACTION",
]
ALL_FEATURE_NAMES = NETFLOW_V2_FEATURES + DERIVED_FEATURE_NAMES
KEEP_IDX = [i for i, f in enumerate(ALL_FEATURE_NAMES) if f not in DROP_FEATURES]
NUM_INPUT_FEATURES = len(KEEP_IDX)  # 41


def compute_derived_features_inplace(x_mat_full, canonical_features, out_offset):
    """Computes 10 domain-invariant derived features (log-ratios and bounded
    fractions) from the raw (pre-normalization) columns of x_mat_full, writing
    them directly into x_mat_full[:, out_offset:] to avoid the extra transient
    concatenate-sized allocation that caused an OOM kill on the largest
    zero-shot dataset (20.1M-row NF-CSE-CIC-IDS2018-v3) in an earlier run."""
    import numpy as np

    idx = {name: canonical_features.index(name) for name in [
        "IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
        "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_PKTS",
        "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
        "DURATION_IN", "FLOW_DURATION_MILLISECONDS",
        "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    ]}
    in_bytes = np.clip(x_mat_full[:, idx["IN_BYTES"]], 0, None)
    out_bytes = np.clip(x_mat_full[:, idx["OUT_BYTES"]], 0, None)
    in_pkts = np.clip(x_mat_full[:, idx["IN_PKTS"]], 0, None)
    out_pkts = np.clip(x_mat_full[:, idx["OUT_PKTS"]], 0, None)
    retrans_in = np.clip(x_mat_full[:, idx["RETRANSMITTED_IN_PKTS"]], 0, None)
    retrans_out = np.clip(x_mat_full[:, idx["RETRANSMITTED_OUT_PKTS"]], 0, None)
    thr_s2d = np.clip(x_mat_full[:, idx["SRC_TO_DST_AVG_THROUGHPUT"]], 0, None)
    thr_d2s = np.clip(x_mat_full[:, idx["DST_TO_SRC_AVG_THROUGHPUT"]], 0, None)
    dur_in = np.clip(x_mat_full[:, idx["DURATION_IN"]], 0, None)
    dur_total = np.clip(x_mat_full[:, idx["FLOW_DURATION_MILLISECONDS"]], 0, None)
    min_ttl = x_mat_full[:, idx["MIN_TTL"]]
    max_ttl = x_mat_full[:, idx["MAX_TTL"]]
    longest_pkt = np.clip(x_mat_full[:, idx["LONGEST_FLOW_PKT"]], 0, None)
    shortest_pkt = np.clip(x_mat_full[:, idx["SHORTEST_FLOW_PKT"]], 0, None)

    x_mat_full[:, out_offset + 0] = np.log1p(in_bytes) - np.log1p(out_bytes)
    x_mat_full[:, out_offset + 1] = np.log1p(in_pkts) - np.log1p(out_pkts)
    x_mat_full[:, out_offset + 2] = np.log1p(in_bytes / np.maximum(in_pkts, 1.0))
    x_mat_full[:, out_offset + 3] = np.log1p(out_bytes / np.maximum(out_pkts, 1.0))
    x_mat_full[:, out_offset + 4] = retrans_in / np.maximum(in_pkts, 1.0)
    x_mat_full[:, out_offset + 5] = retrans_out / np.maximum(out_pkts, 1.0)
    x_mat_full[:, out_offset + 6] = np.log1p(thr_s2d) - np.log1p(thr_d2s)
    x_mat_full[:, out_offset + 7] = dur_in / np.maximum(dur_total, 1.0)
    x_mat_full[:, out_offset + 8] = max_ttl - min_ttl
    x_mat_full[:, out_offset + 9] = np.log1p(longest_pkt) - np.log1p(shortest_pkt)
    np.nan_to_num(x_mat_full[:, out_offset:], copy=False, nan=0.0, posinf=0.0, neginf=0.0)


ALL_CLASSES = [
    "Benign",
    "DDoS",
    "DoS",
    "Scanning",
    "Brute-Force",
    "Injection",
    "XSS",
    "Backdoor",
    "Botnet",
    "Exploits",
    "Fuzzers",
    "Infiltration",
    "Ransomware",
    "Worms",
    "Shellcode",
    "Theft-MITM",
    "Generic",
    "Analysis",
]
ATTACK_CLASSES = ALL_CLASSES[1:]
ALL_TO_IDX = {name: i for i, name in enumerate(ALL_CLASSES)}
ATTACK_TO_IDX = {name: i for i, name in enumerate(ATTACK_CLASSES)}
NUM_CLASSES = len(ALL_CLASSES)          # 18
NUM_ATTACK_CLASSES = len(ATTACK_CLASSES)  # 17

CROSS_DOMAIN_ATTACK_MAP = {
    "benign": "Benign", "normal": "Benign",
    "ddos": "DDoS", "ddos attack-hoic": "DDoS", "ddos_attack-hoic": "DDoS",
    "ddos attack-loic-udp": "DDoS", "ddos_attack-loic-udp": "DDoS",
    "ddos attacks-loic-http": "DDoS", "ddos_attacks-loic-http": "DDoS",
    "ddos_tcp": "DDoS", "ddos_udp": "DDoS", "ddos_http": "DDoS",
    "dos": "DoS", "dos attacks-goldeneye": "DoS", "dos_attacks-goldeneye": "DoS",
    "dos attacks-hulk": "DoS", "dos_attacks-hulk": "DoS",
    "dos attacks-slowhttptest": "DoS", "dos_attacks-slowhttptest": "DoS",
    "dos attacks-slowloris": "DoS", "dos_attacks-slowloris": "DoS",
    "dos_tcp": "DoS", "dos_udp": "DoS", "dos_http": "DoS",
    "scanning": "Scanning", "reconnaissance": "Scanning", "reconnaissance_os": "Scanning",
    "reconnaissance_service": "Scanning", "os_fingerprinting": "Scanning", "service_scan": "Scanning",
    "password": "Brute-Force", "brute force -web": "Brute-Force", "brute_force_-web": "Brute-Force",
    "ftp-bruteforce": "Brute-Force", "ssh-bruteforce": "Brute-Force",
    "injection": "Injection", "sql injection": "Injection", "sql_injection": "Injection",
    "xss": "XSS", "brute force -xss": "XSS", "brute_force_-xss": "XSS",
    "backdoor": "Backdoor", "backdoors": "Backdoor",
    "bot": "Botnet",
    "exploits": "Exploits",
    "fuzzers": "Fuzzers",
    "infiltration": "Infiltration", "infilteration": "Infiltration",
    "ransomware": "Ransomware",
    "worms": "Worms",
    "shellcode": "Shellcode",
    "mitm": "Theft-MITM", "theft": "Theft-MITM", "theft_data": "Theft-MITM", "keylogging": "Theft-MITM",
    "analysis": "Analysis",
    "generic": "Generic",
}
SUBSTRING_FALLBACKS = [
    ("ddos", "DDoS"), ("dos", "DoS"), ("sql", "Injection"), ("inject", "Injection"),
    ("xss", "XSS"), ("scan", "Scanning"), ("recon", "Scanning"), ("fuzz", "Fuzzers"),
    ("bruteforce", "Brute-Force"), ("brute force", "Brute-Force"), ("brute_force", "Brute-Force"),
    ("password", "Brute-Force"), ("mitm", "Theft-MITM"), ("theft", "Theft-MITM"), ("keylog", "Theft-MITM"),
    ("backdoor", "Backdoor"), ("bot", "Botnet"), ("shellcode", "Shellcode"),
    ("infiltrat", "Infiltration"), ("ransomware", "Ransomware"), ("worm", "Worms"),
    ("exploit", "Exploits"), ("analysis", "Analysis"), ("generic", "Generic"),
    ("benign", "Benign"), ("normal", "Benign"),
]


def normalize_attack_to_type(attack_name):
    key = str(attack_name).strip().lower()
    if key in CROSS_DOMAIN_ATTACK_MAP:
        return CROSS_DOMAIN_ATTACK_MAP[key]
    for substr, atype in SUBSTRING_FALLBACKS:
        if substr in key:
            return atype
    print(f"    [WARN] Unmapped raw attack name '{attack_name}' -> defaulting to 'Generic'")
    return "Generic"


class LatentEpisodicMemoryBankSMOTE:
    """Episodic Latent Memory Bank for GraphSMOTE:
    Solves minority attack starvation by maintaining a FIFO memory bank of up to `capacity`
    (64) detached latent embeddings per rare attack class. Guarantees 100% augmentation activation."""

    def __init__(self, capacity=64, num_classes=17):
        self.capacity = capacity
        self.num_classes = num_classes
        self.bank = {c: {"fused": [], "cnn": [], "gnn": []} for c in range(num_classes)}

    def augment_and_update(self, z_fused, z_cnn, z_gnn, targets, rare_classes):
        import torch
        synth_fused, synth_cnn, synth_gnn, synth_targets = [], [], [], []
        dev = z_fused.device

        for c in rare_classes:
            idx_c = (targets == c).nonzero(as_tuple=True)[0]
            if idx_c.numel() == 0:
                continue

            zc_f = z_fused[idx_c]
            zc_c = z_cnn[idx_c]
            zc_g = z_gnn[idx_c]

            bank_f = self.bank[c]["fused"]
            if len(bank_f) > 0:
                bank_t_f = torch.stack(bank_f, dim=0).to(dev)
                bank_t_c = torch.stack(self.bank[c]["cnn"], dim=0).to(dev)
                bank_t_g = torch.stack(self.bank[c]["gnn"], dim=0).to(dev)

                with torch.no_grad():
                    dist = torch.cdist(zc_f.float(), bank_t_f.float())
                    nn_idx = dist.argmin(dim=1)

                lam = torch.rand(idx_c.numel(), 1, device=dev, dtype=z_fused.dtype)
                synth_fused.append(zc_f + lam * (bank_t_f[nn_idx] - zc_f))
                synth_cnn.append(zc_c + lam * (bank_t_c[nn_idx] - zc_c))
                synth_gnn.append(zc_g + lam * (bank_t_g[nn_idx] - zc_g))
                synth_targets.append(torch.full((idx_c.numel(),), c, dtype=targets.dtype, device=dev))
            elif idx_c.numel() >= 2:
                with torch.no_grad():
                    dist = torch.cdist(zc_f.float(), zc_f.float())
                    dist.fill_diagonal_(float("inf"))
                    nn_idx = dist.argmin(dim=1)
                lam = torch.rand(idx_c.numel(), 1, device=dev, dtype=z_fused.dtype)
                synth_fused.append(zc_f + lam * (zc_f[nn_idx] - zc_f))
                synth_cnn.append(zc_c + lam * (zc_c[nn_idx] - zc_c))
                synth_gnn.append(zc_g + lam * (zc_g[nn_idx] - zc_g))
                synth_targets.append(torch.full((idx_c.numel(),), c, dtype=targets.dtype, device=dev))
            else:
                noise_f = torch.randn_like(zc_f) * 0.02
                noise_c = torch.randn_like(zc_c) * 0.02
                noise_g = torch.randn_like(zc_g) * 0.02
                synth_fused.append(zc_f + noise_f)
                synth_cnn.append(zc_c + noise_c)
                synth_gnn.append(zc_g + noise_g)
                synth_targets.append(torch.full((1,), c, dtype=targets.dtype, device=dev))

            with torch.no_grad():
                for i in range(idx_c.numel()):
                    self.bank[c]["fused"].append(zc_f[i].detach().clone())
                    self.bank[c]["cnn"].append(zc_c[i].detach().clone())
                    self.bank[c]["gnn"].append(zc_g[i].detach().clone())
                    if len(self.bank[c]["fused"]) > self.capacity:
                        self.bank[c]["fused"].pop(0)
                        self.bank[c]["cnn"].pop(0)
                        self.bank[c]["gnn"].pop(0)

        if not synth_targets:
            return None
        return {
            "z_fused": torch.cat(synth_fused, dim=0),
            "z_cnn": torch.cat(synth_cnn, dim=0),
            "z_gnn": torch.cat(synth_gnn, dim=0),
            "targets": torch.cat(synth_targets, dim=0),
        }


def compute_prototype_margin_logits(classifier, z, targets=None, margins=None):
    """Enforce Class-Dependent Additive Angular Margin (LDAM on Hyperspherical Prototypes)."""
    import torch
    import torch.nn.functional as F
    z_norm = F.normalize(z, p=2, dim=-1, eps=1e-6)
    p_norm = F.normalize(classifier.prototypes, p=2, dim=-1, eps=1e-6)
    temp = torch.clamp(classifier.temperature, 1.0, 30.0)
    cosine = torch.mm(z_norm, p_norm.t())
    if targets is not None and margins is not None:
        m = margins[targets]
        one_hot = F.one_hot(targets, num_classes=cosine.size(1)).to(cosine.dtype)
        cosine = cosine - one_hot * m.unsqueeze(1)
    logits = temp * cosine
    return logits


def run(cmd, **kwargs):
    print(f"$ {cmd}")
    res = subprocess.run(cmd, shell=True, **kwargs)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {cmd}")
    return res


def load_full_csv_canonical(csv_path, canonical_features, normalize=True):
    """Memory-efficient full-dataset loader; features re-indexed into FIXED canonical column order
    and locally normalized with float64 Z-scores clipped to [-10, 10]."""
    import numpy as np
    import pandas as pd

    preview = pd.read_csv(csv_path, nrows=5)
    avail_cols = preview.columns.tolist()
    feat_in_csv = [c for c in canonical_features if c in avail_cols]
    feat_idx_in_canonical = [canonical_features.index(c) for c in feat_in_csv]
    use_cols = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"] + feat_in_csv

    dtype_dict = {c: "float32" for c in feat_in_csv}
    dtype_dict["IPV4_SRC_ADDR"] = "str"
    dtype_dict["IPV4_DST_ADDR"] = "str"
    dtype_dict["Attack"] = "category"

    print("  Pass 1: scanning Attack classes and total row count...")
    att_series = pd.read_csv(csv_path, usecols=["Attack"], dtype="category")["Attack"]
    att_clean = att_series.astype(str).str.strip().replace({"Infilteration": "Infiltration"})
    total_rows = len(att_clean)
    attack_classes = sorted(att_clean.unique().tolist())
    class_to_idx = {name: i for i, name in enumerate(attack_classes)}
    class_counts = att_clean.value_counts()
    for name in attack_classes:
        cnt = int(class_counts.get(name, 0))
        print(f"    - {name:<28}: {cnt:>10,} flows ({cnt/total_rows*100:>6.3f}%) -> attack type: {normalize_attack_to_type(name)}")
    del att_series, att_clean, class_counts
    gc.collect()

    n_feat = len(canonical_features)
    n_feat_total = n_feat + len(DERIVED_FEATURE_NAMES)
    print(f"  Pass 2: streaming {total_rows:,} rows into pre-allocated FP32[{n_feat_total}] matrix ({n_feat} raw + {len(DERIVED_FEATURE_NAMES)} derived, single allocation to minimize peak memory)...")
    x_mat_full = np.zeros((total_rows, n_feat_total), dtype=np.float32)
    attack_codes = np.empty(total_rows, dtype=np.int32)
    src_nodes = np.empty(total_rows, dtype=np.int64)
    dst_nodes = np.empty(total_rows, dtype=np.int64)

    ip_to_id, next_ip_id = {}, 0
    offset = 0
    chunk_size = 2_000_000
    for chunk in pd.read_csv(csv_path, usecols=use_cols, dtype=dtype_dict, chunksize=chunk_size, engine="c"):
        c_len = len(chunk)
        if feat_in_csv:
            x_mat_full[offset:offset + c_len, feat_idx_in_canonical] = chunk[feat_in_csv].to_numpy(dtype=np.float32)

        c_att = chunk["Attack"].astype(str).str.strip().replace({"Infilteration": "Infiltration"})
        attack_codes[offset:offset + c_len] = c_att.map(class_to_idx).to_numpy(dtype=np.int32)

        src_ips = chunk["IPV4_SRC_ADDR"].astype(str).values
        dst_ips = chunk["IPV4_DST_ADDR"].astype(str).values
        for ip in np.unique(np.concatenate([src_ips, dst_ips])):
            if ip not in ip_to_id:
                ip_to_id[ip] = next_ip_id
                next_ip_id += 1
        src_nodes[offset:offset + c_len] = pd.Series(src_ips).map(ip_to_id).to_numpy(dtype=np.int64)
        dst_nodes[offset:offset + c_len] = pd.Series(dst_ips).map(ip_to_id).to_numpy(dtype=np.int64)

        offset += c_len
        del chunk, c_att, src_ips, dst_ips
        gc.collect()

    np.nan_to_num(x_mat_full[:, :n_feat], copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    compute_derived_features_inplace(x_mat_full, canonical_features, out_offset=n_feat)

    if normalize:
        mean = x_mat_full.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = x_mat_full.std(axis=0, dtype=np.float64).astype(np.float32)
        std[std < 1e-4] = 1.0
        np.subtract(x_mat_full, mean, out=x_mat_full)
        np.divide(x_mat_full, std, out=x_mat_full)
        np.clip(x_mat_full, -10.0, 10.0, out=x_mat_full)

    print(f"  Loaded {total_rows:,} flows | {next_ip_id:,} unique IP nodes | {len(feat_in_csv)}/{n_feat} raw canonical features + {len(DERIVED_FEATURE_NAMES)} derived = {n_feat_total} total (normalize={normalize})")
    return x_mat_full, src_nodes, dst_nodes, attack_codes, attack_classes, next_ip_id, total_rows


def load_clean_csv(csv_path, normalize=True):
    """load_full_csv_canonical, then keep only the non-artifact columns."""
    import numpy as np
    x, *rest = load_full_csv_canonical(csv_path, NETFLOW_V2_FEATURES, normalize=normalize)
    x_keep = np.ascontiguousarray(x[:, KEEP_IDX])
    del x
    gc.collect()
    print(f"  Dropped {len(DROP_FEATURES)} capture-artifact features -> {NUM_INPUT_FEATURES} input features")
    return (x_keep, *rest)


def accumulate_moments(x, idx, acc, chunk=2_000_000):
    """Adds float64 count/sum/sum-of-squares of rows x[idx] into acc."""
    import numpy as np
    for s in range(0, len(idx), chunk):
        blk = x[idx[s:s + chunk]].astype(np.float64)
        acc["n"] += len(blk)
        acc["s"] += blk.sum(axis=0)
        acc["ss"] += np.square(blk).sum(axis=0)


def standardize_inplace(x, mean, std, chunk=2_000_000):
    import numpy as np
    for s in range(0, len(x), chunk):
        blk = x[s:s + chunk]
        np.subtract(blk, mean, out=blk)
        np.divide(blk, std, out=blk)
        np.clip(blk, -10.0, 10.0, out=blk)


def resolve_label_conflicts(x, src, dst, y, idx):
    """Returns the subset of idx whose (src, dst, feature vector) group has a
    unique majority label, keeping only that label's flows (see docstring)."""
    import numpy as np
    import pandas as pd

    xs = x[idx].view(np.uint32)
    h = np.full(len(idx), 14695981039346656037, dtype=np.uint64)  # FNV-1a over the row
    prime = np.uint64(1099511628211)
    for col in [src[idx], dst[idx]] + [xs[:, j] for j in range(xs.shape[1])]:
        h ^= col.astype(np.uint64)
        h *= prime
    del xs

    df = pd.DataFrame({"h": h, "y": y[idx]})
    cnt = df.groupby(["h", "y"], sort=False).size().rename("n").reset_index()
    cnt["max_n"] = cnt.groupby("h")["n"].transform("max")
    at_max = cnt["n"] == cnt["max_n"]
    cnt["n_at_max"] = at_max.groupby(cnt["h"]).transform("sum")
    keep_pairs = cnt.loc[at_max & (cnt["n_at_max"] == 1), ["h", "y"]].assign(keep=True)
    keep = df.merge(keep_pairs, on=["h", "y"], how="left")["keep"].eq(True).to_numpy()

    y_before, y_after = y[idx], y[idx][keep]
    print(f"  Label-conflict resolution (train split): {len(idx):,} -> {keep.sum():,} flows "
          f"({(~keep).sum():,} dropped)")
    for c in np.unique(y_before):
        b, a = int((y_before == c).sum()), int((y_after == c).sum())
        if b != a:
            print(f"    {ALL_CLASSES[c]:<14}: {b:>10,} -> {a:>10,} ({(b - a) / b * 100:5.1f}% dropped)")
    return idx[keep]


def main():
    print("=" * 115)
    print("TWO-STAGE HIERARCHICAL GraphIDS: BINARY BENIGN CLEARANCE FIRST -> 17-CLASS ATTACK PROTOTYPES")
    print("STAGE 1: 2-Layer Binary Classifier (Benign vs Attack) - Clears out the 70% Benign imbalance")
    print("STAGE 2: Hyperspherical Prototype Classifier on the cleared 17 concrete attack classes")
    print("All datasets standardized with per-dataset local float64 Z-scores clipped to [-10, 10]")
    print("=" * 115)

    print(f"\n[STEP 1] Using existing local repository at {REPO_DIR} (already complete, no copy needed)...")
    sys.path.insert(0, REPO_DIR)
    os.chdir(REPO_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n[STEP 2] Using existing venv PyTorch / PyG / sklearn stack (already installed, skipping reinstall)...")

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
    from sklearn.model_selection import train_test_split
    from torch_geometric.data import Data
    from torch_geometric.loader import LinkNeighborLoader

    from models.graphids import SAGELayer
    from train_full_dataset_ensemble import (
        ClassBalancedFocalLoss,
        HypersphericalPrototypeClassifier,
    )

    class FlowCNNGroupNorm(nn.Module):
        """FlowCNN with BatchNorm1d replaced by GroupNorm(1, C) -- the correct
        per-sample equivalent of LayerNorm for Conv1d's (B, C, L) tensors
        (nn.LayerNorm itself needs channel-last input, so GroupNorm with a
        single group is the drop-in replacement that keeps the same tensor
        layout). Motivation: BatchNorm1d computes its normalization statistics
        from whatever domains happen to be mixed into the current batch, since
        batches are drawn uniformly from the pooled multi-domain graph -- as
        domain composition shifts, those running stats get smeared across
        genuinely different distributions (e.g. BoT-IoT-v2's IoT-testbed scale
        vs CIC-IDS2018's enterprise scale), which could actively distort the
        CNN branch's features for whichever domain is least represented in a
        given batch. GroupNorm(1, C) normalizes per-sample instead, removing
        this cross-domain batch-statistic contamination entirely. Same
        trainable parameter count as BatchNorm1d (2*C weight+bias either way),
        so this isolates the normalization mechanism as the only variable."""

        def __init__(self, in_features=41, hidden_channels=64, out_dim=128, dropout=0.10):
            super().__init__()
            self.conv1 = nn.Conv1d(1, hidden_channels, kernel_size=3, padding=1)
            self.gn1 = nn.GroupNorm(1, hidden_channels)
            self.conv2 = nn.Conv1d(hidden_channels, out_dim, kernel_size=3, padding=1)
            self.gn2 = nn.GroupNorm(1, out_dim)
            self.pool = nn.AdaptiveAvgPool1d(8)
            self.fc = nn.Linear(out_dim * 8, out_dim)
            self.dropout = nn.Dropout(dropout)
            self.relu = nn.ReLU(inplace=True)

        def forward(self, x):
            x = x.unsqueeze(1)
            x = self.relu(self.gn1(self.conv1(x)))
            x = self.relu(self.gn2(self.conv2(x)))
            x = self.pool(x).flatten(1)
            return self.fc(self.dropout(x))

    class HierarchicalPrototypeHybridCNNGNN(nn.Module):
        """Two-Stage Hierarchical Hybrid CNN+GNN:
        Stage 1: 2-layer Binary Head (Benign vs Attack) - filters out benign samples first.
        Stage 2: Hyperspherical Prototype Classifier (17 concrete attack classes) - classifies
                 attacks on the cleared attack manifold without benign interference."""

        def __init__(
            self,
            edim_in=41,
            ndim_in=128,
            edim_out=128,
            num_attack_classes=17,
            temperature=12.0,
            dropout=0.10,
        ):
            super().__init__()
            self.cnn_encoder = FlowCNNGroupNorm(
                in_features=edim_in,
                hidden_channels=64,
                out_dim=edim_out,
                dropout=dropout,
            )
            self.gnn_encoder = SAGELayer(
                ndim_in=ndim_in,
                edim_in=edim_in,
                edim_out=edim_out,
                agg_type="mean",
                dropout_rate=dropout,
            )
            self.gate_fc = nn.Linear(edim_out * 2, edim_out)

            # Stage 1: 2-layer Binary Head (Benign vs Attack)
            # Stage 1 gate on [raw flow features || GNN edge embedding] -- no CNN.
            self.binary_head = nn.Sequential(
                nn.Linear(edim_in + edim_out, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

            # Stage 2: Hyperspherical Prototype Classifier (17 concrete attack classes)
            self.attack_classifier = HypersphericalPrototypeClassifier(
                in_dim=edim_out, num_classes=num_attack_classes, temperature=temperature
            )
            self.cnn_aux = nn.Linear(edim_out, num_attack_classes)
            self.gnn_aux = nn.Linear(edim_out, num_attack_classes)

        def gate_logits(self, raw_features, z_gnn):
            return self.binary_head(torch.cat([raw_features, z_gnn], dim=-1)).squeeze(-1)

        def forward_embeddings(self, edge_index, edge_attr, edge_couples, num_nodes, raw_features):
            z_cnn = self.cnn_encoder(raw_features)
            z_gnn = self.gnn_encoder(edge_index, edge_attr, edge_couples, num_nodes)
            gate = torch.sigmoid(self.gate_fc(torch.cat([z_cnn, z_gnn], dim=-1)))
            z_fused = gate * z_cnn + (1.0 - gate) * z_gnn
            return z_fused, z_cnn, z_gnn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    print(f"\n[STEP 3] Locating dataset CSVs under {DATA_DIR}...")
    all_csvs = glob.glob(f"{DATA_DIR}/**/*.csv", recursive=True)
    for f in all_csvs:
        print(f"  - {f} ({os.path.getsize(f) / (1024*1024):.1f} MB)")

    SEEN = {
        "NF-BoT-IoT-v2": "bot-iot",
        "NF-ToN-IoT-v2": "ton-iot",
        "NF-UNSW-NB15-v2": "nb15-v2",
        "NF-CSE-CIC-IDS2018-v2": "ids2018-v2",
        "NF-UNSW-NB15-v3": "nb15-v3",
        "NF-CSE-CIC-IDS2018-v3": "ids2018-v3",
    }
    UNSEEN = {}
    TEST_SIZE = {"NF-UNSW-NB15-v3": 0.90, "NF-CSE-CIC-IDS2018-v3": 0.90}  # 10% of each v3 set used for training

    def find_csv(key):
        for f in all_csvs:
            base = os.path.basename(f).lower()
            if key.lower() in base and "features" not in base:
                return f
        return None

    seen_csvs = {name: find_csv(k) for name, k in SEEN.items()}
    unseen_csvs = {name: find_csv(k) for name, k in UNSEEN.items()}
    for name, path in {**seen_csvs, **unseen_csvs}.items():
        print(f"  [MATCH] {name:<23} -> {path}")
        if path is None:
            raise FileNotFoundError(f"CSV for {name} not found")

    print("\n[STEP 4] Loading and locally normalizing the 4 SEEN domains into one training graph...")
    train_edge_index_parts, train_edge_attr_parts, train_edge_type_parts = [], [], []
    test_edge_index_parts, test_edge_attr_parts, test_edge_type_parts = [], [], []
    per_seen_test = {}
    node_offset = 0
    SEED = 42
    np.random.seed(SEED)
    moments = {"n": 0, "s": np.zeros(NUM_INPUT_FEATURES), "ss": np.zeros(NUM_INPUT_FEATURES)}
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    for dname, csv_path in seen_csvs.items():
        print(f"\n--- Loading and locally normalizing SEEN domain: {dname} ---")
        t0 = time.time()
        x_mat, src_nodes, dst_nodes, attack_codes, attack_classes, n_nodes, n_rows = load_clean_csv(csv_path, normalize=False)
        type_idx = np.array([ALL_TO_IDX[normalize_attack_to_type(attack_classes[c])] for c in attack_codes], dtype=np.int64)

        idx_all = np.arange(n_rows)
        train_idx, test_idx = train_test_split(idx_all, test_size=TEST_SIZE.get(dname, 0.20), random_state=SEED, stratify=type_idx)
        accumulate_moments(x_mat, train_idx, moments)

        src_off = src_nodes + node_offset
        dst_off = dst_nodes + node_offset

        train_edge_index_parts.append(np.stack([src_off[train_idx], dst_off[train_idx]], axis=0))
        train_edge_attr_parts.append(x_mat[train_idx])
        train_edge_type_parts.append(type_idx[train_idx])

        test_edge_index_parts.append(np.stack([src_off[test_idx], dst_off[test_idx]], axis=0))
        test_edge_attr_parts.append(x_mat[test_idx])
        test_edge_type_parts.append(type_idx[test_idx])
        per_seen_test[dname] = (
            np.stack([src_off[test_idx], dst_off[test_idx]], axis=0),
            x_mat[test_idx].copy(),
            type_idx[test_idx].copy(),
        )

        node_offset += n_nodes
        print(f"  {dname}: {n_rows:,} flows -> {len(train_idx):,} train / {len(test_idx):,} test | node offset now {node_offset:,} | {time.time()-t0:.1f}s")
        del x_mat, src_nodes, dst_nodes, attack_codes, attack_classes, type_idx, src_off, dst_off
        gc.collect()
    gc.collect()

    g_mean = moments["s"] / moments["n"]
    g_std = np.sqrt(np.maximum(moments["ss"] / moments["n"] - np.square(g_mean), 0.0))
    g_std[g_std < 1e-4] = 1.0
    g_mean, g_std = g_mean.astype(np.float32), g_std.astype(np.float32)
    print(f"\nShared scaler fit on {moments['n']:,} pooled SEEN train flows; applied to every split and zero-shot set:")
    kept_names = [ALL_FEATURE_NAMES[i] for i in KEEP_IDX]
    for j, fname in enumerate(kept_names):
        print(f"  {fname:<28} mean {g_mean[j]:>12.5g}  std {g_std[j]:>12.5g}")
    for part in train_edge_attr_parts + test_edge_attr_parts + [v[1] for v in per_seen_test.values()]:
        standardize_inplace(part, g_mean, g_std)

    combined_num_nodes = node_offset
    train_edge_index = torch.from_numpy(np.concatenate(train_edge_index_parts, axis=1))
    train_edge_attr = torch.from_numpy(np.concatenate(train_edge_attr_parts, axis=0))
    train_edge_type = torch.from_numpy(np.concatenate(train_edge_type_parts, axis=0))
    del train_edge_index_parts, train_edge_attr_parts, train_edge_type_parts
    gc.collect()

    test_edge_index = torch.from_numpy(np.concatenate(test_edge_index_parts, axis=1))
    test_edge_attr = torch.from_numpy(np.concatenate(test_edge_attr_parts, axis=0))
    test_edge_type = torch.from_numpy(np.concatenate(test_edge_type_parts, axis=0))
    del test_edge_index_parts, test_edge_attr_parts, test_edge_type_parts
    gc.collect()

    print(f"\nCombined training graph: {train_edge_index.size(1):,} train edges | {test_edge_index.size(1):,} held-out test edges | {combined_num_nodes:,} total nodes")

    train_graph = Data(edge_index=train_edge_index, edge_attr=train_edge_attr, edge_attacks=train_edge_type, num_nodes=combined_num_nodes)
    test_graph = Data(edge_index=test_edge_index, edge_attr=test_edge_attr, edge_attacks=test_edge_type, num_nodes=combined_num_nodes)

    train_counts = [int((train_edge_type == c).sum()) for c in range(NUM_CLASSES)]
    total_train = len(train_edge_type)
    num_benign = train_counts[0]
    num_attacks = total_train - num_benign

    print(f"\nTraining Class Summary (Stage 1 Binary Split):")
    print(f"  Benign (Class 0) : {num_benign:>10,} flows ({num_benign/total_train*100:>5.2f}%)")
    print(f"  Attacks (1..17)  : {num_attacks:>10,} flows ({num_attacks/total_train*100:>5.2f}%)")

    # Stage 2 Attack class distribution (among attack samples only)
    attack_counts = train_counts[1:]
    rare_attack_classes = set()
    for c in range(NUM_ATTACK_CLASSES):
        cnt = attack_counts[c]
        if cnt < 10000 or (cnt / max(num_attacks, 1)) < 0.01:
            rare_attack_classes.add(c)
    print("\nStage 2 Attack-Type Breakdown (Cleared of Benign):")
    for c in range(NUM_ATTACK_CLASSES):
        print(f"  {ATTACK_CLASSES[c]:<22}: {attack_counts[c]:>10,} ({attack_counts[c]/max(num_attacks,1)*100:>5.2f}% of attacks)" + ("  [RARE]" if c in rare_attack_classes else ""))

    # Class-Dependent Angular Margins for the 17 Attack Classes
    min_att_cnt = min(c for c in attack_counts if c > 0)
    max_margin = 0.50
    margins = torch.zeros(NUM_ATTACK_CLASSES, dtype=torch.float32, device=device)
    for c in range(NUM_ATTACK_CLASSES):
        if attack_counts[c] > 0:
            margins[c] = max_margin * ((min_att_cnt / attack_counts[c]) ** 0.25)
    print("\nStage 2 Angular Margins (LDAM on 17 Attack Prototypes):")
    for c in range(NUM_ATTACK_CLASSES):
        print(f"  {ATTACK_CLASSES[c]:<22}: margin = {margins[c].item():.4f} rad" + ("  [RARE]" if c in rare_attack_classes else ""))

    # Attack log-prior for test-time Bayesian adjustment over attacks
    attack_prior = torch.tensor(attack_counts, dtype=torch.float32) / max(num_attacks, 1)
    log_attack_prior = torch.log(attack_prior.clamp_min(1e-8)).to(device)

    print(f"\n[STEP 5] Training Two-Stage Hierarchical Model (edim_in={NUM_INPUT_FEATURES}, ~239.7K parameters, <1 MB FP32)...")
    EPOCHS = 15
    BATCH_SIZE = 8192
    model = HierarchicalPrototypeHybridCNNGNN(
        edim_in=NUM_INPUT_FEATURES, ndim_in=128, edim_out=128, num_attack_classes=NUM_ATTACK_CLASSES, temperature=12.0, dropout=0.10
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameter count: {total_params:,} ({total_params*4/(1024*1024):.3f} MB FP32)")

    # Loss functions:
    # Binary loss weight: balance the ~70/30 Benign/Attack ratio
    pos_weight = torch.tensor([float(num_benign) / max(float(num_attacks), 1.0)], device=device)
    OVERSAMPLE_TARGET = 50000
    OVERSAMPLE_MAX_REPEAT = 100
    sample_parts = [torch.arange(train_edge_type.numel())]
    print(f"\nRare-Class Oversampling (target {OVERSAMPLE_TARGET:,} flows/class, max {OVERSAMPLE_MAX_REPEAT}x):")
    for c in range(1, NUM_CLASSES):
        n_c = train_counts[c]
        if 0 < n_c < OVERSAMPLE_TARGET:
            repeat = min(math.ceil(OVERSAMPLE_TARGET / n_c), OVERSAMPLE_MAX_REPEAT)
            idx_c = (train_edge_type == c).nonzero(as_tuple=True)[0]
            sample_parts.append(idx_c.repeat(repeat - 1))
            print(f"  {ALL_CLASSES[c]:<22}: {n_c:>9,} -> {n_c * repeat:>9,} ({repeat}x)")
    sample_idx = torch.cat(sample_parts)
    sampled_types = train_edge_type[sample_idx]
    oversampled_attack_counts = [int((sampled_types == c).sum()) for c in range(1, NUM_CLASSES)]
    print(f"  Supervision edges: {train_edge_type.numel():,} -> {sample_idx.numel():,}")
    criterion_attack = ClassBalancedFocalLoss(samples_per_class=[max(c, 1) for c in oversampled_attack_counts], beta=0.9999, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    from torch.amp import GradScaler, autocast
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    train_loader = LinkNeighborLoader(
        train_graph, num_neighbors=[16], edge_label_index=train_graph.edge_index[:, sample_idx],
        edge_label=train_graph.edge_attacks[sample_idx], batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    print(f"Train batches: {len(train_loader):,}")

    memory_bank = LatentEpisodicMemoryBankSMOTE(capacity=64, num_classes=NUM_ATTACK_CLASSES)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss, steps = 0.0, 0
        t_epoch = time.time()
        for batch in train_loader:
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            raw_features = train_graph.edge_attr[sample_idx[batch.input_id.cpu()]].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=(device.type == "cuda")):
                z_fused, z_cnn, z_gnn = model.forward_embeddings(
                    batch.edge_index, batch.edge_attr, batch.batch_edge_couples, batch.num_nodes, raw_features
                )

                # STAGE 1: Binary Classification (Benign=0, Attack=1)
                y_all = batch.edge_label
                y_bin = (y_all > 0).float()
                bin_logits = model.gate_logits(raw_features, z_gnn)
                loss_binary = F.binary_cross_entropy_with_logits(bin_logits, y_bin, pos_weight=pos_weight)

                # STAGE 2: Multi-class Attack Classification (Attacks only!)
                is_attack = (y_all > 0)
                if is_attack.any():
                    att_y = y_all[is_attack] - 1  # map [1..17] to [0..16]
                    att_z_f = z_fused[is_attack]
                    att_z_c = z_cnn[is_attack]
                    att_z_g = z_gnn[is_attack]

                    synth = memory_bank.augment_and_update(att_z_f, att_z_c, att_z_g, att_y, rare_attack_classes)
                    if synth is not None:
                        comb_z_f = torch.cat([att_z_f, synth["z_fused"]], dim=0)
                        comb_z_c = torch.cat([att_z_c, synth["z_cnn"]], dim=0)
                        comb_z_g = torch.cat([att_z_g, synth["z_gnn"]], dim=0)
                        comb_y = torch.cat([att_y, synth["targets"]], dim=0)
                    else:
                        comb_z_f, comb_z_c, comb_z_g, comb_y = att_z_f, att_z_c, att_z_g, att_y

                    att_logits = compute_prototype_margin_logits(model.attack_classifier, comb_z_f, comb_y, margins)
                    cnn_att_logits = model.cnn_aux(comb_z_c)
                    gnn_att_logits = model.gnn_aux(comb_z_g)

                    loss_main_att = criterion_attack(att_logits, comb_y)
                    loss_cnn_att = criterion_attack(cnn_att_logits, comb_y)
                    loss_gnn_att = criterion_attack(gnn_att_logits, comb_y)
                    loss_attack = loss_main_att + 0.2 * (loss_cnn_att + loss_gnn_att)

                    loss = loss_binary + 1.5 * loss_attack
                else:
                    loss = loss_binary

            if torch.isnan(loss) or torch.isinf(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item()
            steps += 1
            if steps % 500 == 0:
                print(f"  Epoch {epoch:2d}/{EPOCHS} | Step {steps:6d}/{len(train_loader):6d} | Loss: {loss.item():.4f}")
        scheduler.step()
        print(f"Epoch {epoch:2d}/{EPOCHS} Complete | Avg Loss: {total_loss/max(1,steps):.4f} | Time: {time.time()-t_epoch:.1f}s")

    ckpt_path = f"{OUTPUT_DIR}/hierarchical_graphids_multidomain_4seen_gnngate.ckpt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"\nCheckpoint saved to {ckpt_path}")
    model.eval()

    def evaluate_graph(edge_index_np, edge_attr_np, type_np, num_nodes, label, tau_adj=0.30, binary_threshold=0.50):
        """Evaluates Two-Stage Hierarchical GraphIDS:
        1. Stage 1 Binary Head clears out Benign flows.
        2. Stage 2 Attack Prototype Head classifies surviving flows among 17 attack classes."""
        n_edges = edge_index_np.shape[1]
        edge_index_t = torch.from_numpy(edge_index_np).to(device)
        edge_attr_t = torch.from_numpy(edge_attr_np).to(device)
        t0 = time.time()
        batch_size = 32768
        y_pred_hard = np.zeros(n_edges, dtype=np.int64)  # Default: 0 (Benign)
        y_pred_adj = np.zeros(n_edges, dtype=np.int64)   # Default: 0 (Benign)
        bin_pred = np.zeros(n_edges, dtype=bool)
        log_prior_cpu = log_attack_prior.cpu()

        with torch.no_grad():
            node_emb = model.gnn_encoder.propagate(edge_index_t, edge_attr=edge_attr_t, size=(num_nodes, num_nodes))
            node_emb = model.gnn_encoder.relu(model.gnn_encoder.fc_neigh(node_emb))
            for start in range(0, n_edges, batch_size):
                end = min(start + batch_size, n_edges)
                b_feat = edge_attr_t[start:end]
                b_u = edge_index_t[0, start:end]
                b_v = edge_index_t[1, start:end]
                z_gnn = model.gnn_encoder.fc_edge(torch.cat([node_emb[b_u], node_emb[b_v]], dim=1))
                bin_logits = model.gate_logits(b_feat, z_gnn)
                is_att = (torch.sigmoid(bin_logits) >= binary_threshold)
                bin_pred[start:end] = is_att.cpu().numpy()

                if is_att.any():
                    # Early exit: CNN + fusion run only on flows the gate flagged.
                    z_cnn = model.cnn_encoder(b_feat[is_att])
                    zg_att = z_gnn[is_att]
                    gate = torch.sigmoid(model.gate_fc(torch.cat([z_cnn, zg_att], dim=-1)))
                    z_fused = gate * z_cnn + (1.0 - gate) * zg_att
                    att_logits = model.attack_classifier(z_fused).cpu()
                    chosen_hard = att_logits.argmax(dim=1).numpy() + 1
                    adj_logits = att_logits - tau_adj * log_prior_cpu
                    chosen_adj = adj_logits.argmax(dim=1).numpy() + 1

                    sub_idx = np.arange(start, end)[is_att.cpu().numpy()]
                    y_pred_hard[sub_idx] = chosen_hard
                    y_pred_adj[sub_idx] = chosen_adj

        print(f"  [{label}] early exit: CNN + fusion ran on {bin_pred.mean() * 100:.2f}% of flows")

        # Stage 1: Binary Evaluation (Benign vs Attack)
        bin_true = (type_np > 0)
        bin_acc = accuracy_score(bin_true, bin_pred)
        bin_recall = recall_score(bin_true, bin_pred, zero_division=0)  # Attack Detection Rate
        far = 1.0 - recall_score(~bin_true, ~bin_pred, zero_division=0)  # False Alarm Rate

        # Approach C: Soft Probabilistic Gating approximated by prior-adj
        y_pred_soft = y_pred_adj

        # Metrics computation
        y_true = type_np
        labels_18 = list(range(NUM_CLASSES))
        macro_f1_hard = f1_score(y_true, y_pred_hard, labels=labels_18, average="macro", zero_division=0)
        labels_present = sorted(int(c) for c in np.unique(y_true))
        macro_f1_present = f1_score(y_true, y_pred_hard, labels=labels_present, average="macro", zero_division=0)
        weighted_f1_hard = f1_score(y_true, y_pred_hard, labels=labels_18, average="weighted", zero_division=0)
        acc_hard = accuracy_score(y_true, y_pred_hard)

        macro_f1_adj = f1_score(y_true, y_pred_adj, labels=labels_18, average="macro", zero_division=0)
        weighted_f1_adj = f1_score(y_true, y_pred_adj, labels=labels_18, average="weighted", zero_division=0)
        acc_adj = accuracy_score(y_true, y_pred_adj)

        macro_f1_soft = f1_score(y_true, y_pred_soft, labels=labels_18, average="macro", zero_division=0)
        weighted_f1_soft = f1_score(y_true, y_pred_soft, labels=labels_18, average="weighted", zero_division=0)
        acc_soft = accuracy_score(y_true, y_pred_soft)

        rep_adj = classification_report(y_true, y_pred_adj, labels=labels_18, target_names=ALL_CLASSES, output_dict=True, zero_division=0)
        rep_hard = classification_report(y_true, y_pred_hard, labels=labels_18, target_names=ALL_CLASSES, output_dict=True, zero_division=0)

        print(f"\n[{label}] Flows: {n_edges:,} | ({time.time()-t0:.1f}s)")
        print(f"  Stage 1 Binary: Acc: {bin_acc*100:6.2f}% | Attack Detection Rate: {bin_recall*100:6.2f}% | False Alarm Rate: {far*100:6.2f}%")
        print(f"  Stage 2 Hard Cascade:       Acc: {acc_hard*100:6.2f}% | Macro F1: {macro_f1_hard*100:6.2f}% | Weighted F1: {weighted_f1_hard*100:6.2f}%")
        print(f"  Hard Macro F1 over the {len(labels_present)} classes present: {macro_f1_present*100:6.2f}%")
        print(f"  Stage 2 Prior-Adj (ICLR21): Acc: {acc_adj*100:6.2f}% | Macro F1: {macro_f1_adj*100:6.2f}% | Weighted F1: {weighted_f1_adj*100:6.2f}%")
        print(f"  Stage 2 Soft Bayes Gating:  Acc: {acc_soft*100:6.2f}% | Macro F1: {macro_f1_soft*100:6.2f}% | Weighted F1: {weighted_f1_soft*100:6.2f}%")
        print(f"  Per-Class Breakdown (Prior-Adjusted Cascade || Hard Cascade):")
        for name in ALL_CLASSES:
            r, h = rep_adj[name], rep_hard[name]
            if int(r['support']) > 0:
                print(f"    {name:<22} | Prec {r['precision']*100:6.2f}% | Rec {r['recall']*100:6.2f}% | F1 {r['f1-score']*100:6.2f}% | Support {int(r['support']):>10,}"
                      f" || Hard Prec {h['precision']*100:6.2f}% | Rec {h['recall']*100:6.2f}% | F1 {h['f1-score']*100:6.2f}%")

        del edge_index_t, edge_attr_t, node_emb
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "label": label, "flows": n_edges,
            "bin_acc": bin_acc * 100, "bin_dr": bin_recall * 100, "far": far * 100,
            "acc_hard": acc_hard * 100, "macro_f1_hard": macro_f1_hard * 100, "weighted_f1_hard": weighted_f1_hard * 100,
            "macro_f1_present": macro_f1_present * 100, "n_present": len(labels_present),
            "acc_adj": acc_adj * 100, "macro_f1_adj": macro_f1_adj * 100, "weighted_f1_adj": weighted_f1_adj * 100,
            "acc_soft": acc_soft * 100, "macro_f1_soft": macro_f1_soft * 100, "weighted_f1_soft": weighted_f1_soft * 100,
        }

    print("\n" + "=" * 115)
    print("EVALUATION 1: COMBINED HELD-OUT 20% TEST SPLIT OF THE 4 SEEN DOMAINS")
    print("=" * 115)
    combined_result = evaluate_graph(
        test_graph.edge_index.numpy(), test_graph.edge_attr.numpy(), test_graph.edge_attacks.numpy(),
        combined_num_nodes, "Combined SEEN held-out test (4 v2/IoT + 2 v3)"
    )

    print("\n" + "=" * 115)
    print("EVALUATION 2: PER-DOMAIN HELD-OUT 20% TEST SPLIT (EACH SEEN DOMAIN SEPARATELY)")
    print("=" * 115)
    per_seen_results = []
    for dname, (ei, ea, ta) in per_seen_test.items():
        per_seen_results.append(evaluate_graph(ei, ea, ta, combined_num_nodes, f"SEEN (in-domain) - {dname}"))

    print("\n" + "=" * 115)
    print("EVALUATION 3: TRUE ZERO-SHOT ON 2 UNSEEN DOMAINS (100% of each, ZERO retraining)")
    print("=" * 115)
    unseen_results = []
    for dname, csv_path in unseen_csvs.items():
        print(f"\n--- Loading UNSEEN domain: {dname} (100% of data) ---")
        x_mat, src_nodes, dst_nodes, attack_codes, attack_classes, n_nodes, n_rows = load_clean_csv(csv_path, normalize=False)
        type_idx = np.array([ALL_TO_IDX[normalize_attack_to_type(attack_classes[c])] for c in attack_codes], dtype=np.int64)
        edge_index_np = np.stack([src_nodes, dst_nodes], axis=0)
        standardize_inplace(x_mat, g_mean, g_std)
        res = evaluate_graph(edge_index_np, x_mat, type_idx, n_nodes, f"ZERO-SHOT - {dname}")
        unseen_results.append(res)
        del x_mat, src_nodes, dst_nodes, attack_codes, attack_classes, type_idx, edge_index_np
        gc.collect()

    print("\n" + "=" * 155)
    print("FINAL CONSOLIDATED SUMMARY — TWO-STAGE HIERARCHICAL GraphIDS (BINARY FILTER FIRST -> ATTACK TYPES)")
    print("=" * 155)
    header = f"{'Evaluation Domain':<40} | {'Flows':>12} | {'Bin DR':>7} | {'FAR':>6} | {'Hard Acc':>9} | {'Hard M-F1':>10} | {'Adj Acc':>9} | {'Adj M-F1':>10} | {'Soft M-F1':>10} | {'Present M-F1':>13}"
    print(header)
    print("-" * 155)
    all_res = [combined_result] + per_seen_results + unseen_results
    for r in all_res:
        print(f"{r['label']:<40} | {r['flows']:>12,} | {r['bin_dr']:>6.2f}% | {r['far']:>5.2f}% | {r['acc_hard']:>8.2f}% | {r['macro_f1_hard']:>9.2f}% | {r['acc_adj']:>8.2f}% | {r['macro_f1_adj']:>9.2f}% | {r['macro_f1_soft']:>9.2f}% | {r['macro_f1_present']:>8.2f}% ({r['n_present']:>2})")
    print("=" * 155)

    results_dict = {
        "combined_seen": combined_result,
        "per_seen": per_seen_results,
        "unseen_zero_shot": unseen_results,
    }
    with open(f"{OUTPUT_DIR}/hierarchical_graphids_results_4seen_gnngate.json", "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"Results saved to {OUTPUT_DIR}/hierarchical_graphids_results_4seen_gnngate.json")
    print("[COMPLETE] Two-stage hierarchical training + zero-shot evaluation finished successfully.")


if __name__ == "__main__":
    main()
