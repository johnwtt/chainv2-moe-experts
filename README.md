# Chain-v2 MoE Experts (V2)

Defensive Mixture-of-Experts (MoE) classification head, ClickHouse-fed ModernBERT-base V2 training/calibration pipeline, Tier-1 + `ChainMoE-RL` 1,000+ host production cascade, and safe multi-victim behavioral telemetry simulator.

## Architecture

- **`chainv2_moe/model.py`**: `ChainMoE` head with 7 per-family attack experts sharing an upstream telemetry encoder (`ModernBERT-base` 149M or mini-BERT), gate supervision, load-balance regularization, and one-vs-rest specialist log-odds heads (`c2_tasking_beacon`, `exfiltration`, `lateral_movement`, plus configurable `exploitation` in V3).
- **`scripts/ent_chainmoe_v2.py` & `scripts/ent_ch_chainmoe_eval.py`**: ClickHouse-fed (`idslab_ml.flows`) trainer & evaluator with long-horizon cadence context (`--long`, `MAXLEN=384`), shortcut mitigation (`--mitigate`, `--load-aug 16`, `--edr-dropout`), clean live-EDR calibration (`--clean-cal`), extra EDR-rich attack capture support (`--extra-attack-caps`), and calibrated specialist union gating (strictly on held-out training benign; zero test-set tuning).
- **`scripts/ent_tier1_rl_cascade.py`**: 3-tier enterprise deployment cascade for 1,000+ hosts — Tier-1 LightGBM CPU pre-filter (with mandatory EDR-ancestry bypass), Tier-2 ModernBERT + ChainMoE, and Tier-3 `ChainMoE-RL` 3-action (`BENIGN` / `SUSPECT` / `ALERT`) contextual bandit with FAR-gated promotion (`max_far=0.01`) and ClickHouse `idslab_ml.rl_feedback` closed-loop table.
- **`scripts/ent_safe_sim.py`**: Safe, non-offensive multi-victim behavioral telemetry & traffic simulator (`ent-ws21..26` + `ent-dvwa`) with `SandboxWatchdog`, live EDR preflight gate, and 12 C2 / C2-exfiltration behavioral twins (`--c2-suite` / `--c2-only`).

## Connect to the Encoder

```python
from chainv2_moe import CLASSES, ChainMoE

head = ChainMoE(encoder.config.hidden_size).to(device)
pooled = encoder(**tokenized_batch).last_hidden_state[:, 0]
outputs = head(pooled)
loss = head.training_loss(outputs, labels)  # torch.long indices into CLASSES
loss.backward()
```

## V2 Holdout Benchmark (`entTLS1`, `ModernBERT-base` 149M)

Calibrated strictly on held-out training benign (`241,894` flows, `--mitigate --load-aug 16 --edr-dropout 0.25 --long`):

| Split | FAR | bin_F1 | mean_recall | macro_F1 | `load` flip | `tcp_win` flip | `brute_force` | `l2_attack` | `lateral_movement` | `recon_scan` | `exfiltration` | `c2_tasking_beacon` | `exploitation` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `entTLS1/span` | **0.0010** | **0.9563** | 0.7052 | 0.5922 | **0.0007** | **0.0000** | 1.0000 | 0.9981 | 0.9231 | 0.9148 | 0.7273 | 0.1900 | 0.1829 |
| `entTLS1/erspan` | **0.0012** | 0.9524 | 0.7120 | 0.5419 | **0.0008** | **0.0000** | 1.0000 | 0.9981 | 1.0000 | 0.9140 | 0.7091 | 0.1557 | 0.2073 |

V3 (`--specialists c2_tasking_beacon exfiltration exploitation lateral_movement --extra-attack-caps capR8 capR9 --clean-cal --attack-per-batch 24 --edr-dropout 0.10`) targets `>= 80%` on both `c2_tasking_beacon` and `exploitation`.

## V1 Checkpoint: Flow History (`v1.0.0` Release)

**Recommended checkpoint. It replaces the `v2.0.0`, `v4.0.0` and `v9.0.0` releases, although its version number is lower.** Deployment on Linux: [DEPLOY_LINUX_V1.md](DEPLOY_LINUX_V1.md).

V1 (called v10i in the code and result files) gives ModernBERT-base + ChainMoE the recent flow history of each flow: up to 6 earlier flows opened by an ancestor process and the 10 latest flows of the same host (`scripts/ent_hist.py`). It is trained on real Caldera operations (`netTrain1`, `netTrain2`) and production benign traffic. It needs no ancestor gate.

FAR is per flow; F1 and recall are per host x 15 minutes. The thresholds were fixed before `netTest3` and `netRed1` were scored.

| Test | Feed | FAR | Mean recall | Macro-F1 | C2 F1 | Exfil F1 | Recon F1 | Lateral F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `netTest3`, 120 incidents | `span` | 0.0003 | 0.985 | 0.969 | 0.99 | 0.97 | 0.97 | 0.92 |
| `netTest3`, 120 incidents | `erspan` | 0.0002 | 0.983 | 0.974 | 1.00 | 0.97 | 0.97 | 0.94 |
| `netRed1`, 56 incidents, unseen techniques | `span` | 0.0002 | 0.836 | 0.870 | 0.98 | 0.71 | 0.81 | 0.86 |
| `netRed1`, 56 incidents, unseen techniques | `erspan` | 0.0001 | 0.811 | 0.865 | 0.98 | 0.71 | 0.81 | 0.83 |

`netRed1` uses 13 slower or stealthier techniques that are not in the training data (`scripts/ent_red.py`). V1 raised an alert on 51 of the 56 incidents on `span` and 50 on `erspan`, with the right family on 47 and 46. Per technique: [netRed1_results.txt](checkpoints/v1/netRed1_results.txt), [netTest3_results.txt](checkpoints/v1/netTest3_results.txt).

Limits:

- On `netRed1` exfiltration F1 is below the 0.80 target. DNS drip exfiltration is the weakest technique: 2 of 4 incidents raised an alert.
- On the unseen techniques the model finds the incident but not every flow: it flags 6% of the slow-scan flows and 11 to 14% of the SOCKS-pivot flows.
- Without EDR data lateral movement drops to F1 0.65 (`netTest1` + `netTest2`, `span`) and FAR rises to 0.0010.
- Production FAR was below 0.0001 (2 alerts in 20,833 sampled flows), on the same morning as the production training windows. Another day has not been tested. The same design without production benign in training had 6.7% false alarms there, so retrain on your own benign traffic.
- All attack captures come from one lab and one generator. SYN scans and ICMP exfiltration through raw sockets were not tested, because the EDR reports no connection for them.
- Alert floor 4.0 was chosen on `netTest1` and `netTest2`; scores on those two runs are not independent.
- The capture generator is not in the repository because it contains lab passwords. `tests/test_ent_safe_sim.py` needs it and cannot run without it.

```bash
gh release download v1.0.0 -R johnwtt/chainv2-moe-experts
sha256sum -c SHA256SUMS.txt
tar -xzf chainmoe-v1-modernbert.tar.gz
```

### Files from the earlier GraphIDS model and ARP extraction

`scripts/v10.py` imports older evaluation helpers (`bert_v2_eval.py`, `eval_round2.py`, `lab_detect.py`), and these import the files of our earlier GNN-gate + CNN detector. V1 does not run that detector, but it does not start without the files. The tag `v1.0.0` lacks them; the branch `release/v1` has them.

- `scripts/run_local_4seen_gnngate.py`: training and evaluation of the GNN-gate + CNN detector. Its data and output paths are those of the lab server.
- `scripts/train_full_dataset_ensemble.py`, `scripts/models/ensemble_cnn_gnn.py`: its CNN and prototype classifier.
- `scripts/models/graphids.py`: graph layers from [GraphIDS](https://github.com/lorenzo9uerra/GraphIDS), modified, Apache License 2.0 (`scripts/models/LICENSE.graphids`).
- `scripts/pcap2arp.py`: ARP records per source MAC and 10 s window from a switch mirror capture (requests, replies, gratuitous ARP, unsolicited replies, targets, conflicts), because NetFlow has no ARP. V1 does not use these records as input. Usage: `python3 scripts/pcap2arp.py capture.pcap scenarios.csv out_arp.csv`.

## V9 Checkpoint + Ancestor Gate (`v9.0.0` Release)

**Intermediate checkpoint: it does not meet the per-incident F1 target (macro-F1 > 0.80, every class >= 0.80).**

V9 is trained on real Caldera operations labelled by the process that opened each connection (`netTrain1`) plus production benign traffic, with an 8-level process-ancestor feature. The filter (`scripts/gate_eval.py`) drops a `recon_scan` or `lateral_movement` alert when the process is known and none of its 8 ancestors made an outbound connection.

Held-out Caldera runs `netTest1` + `netTest2` pooled (72 incidents). FAR is per flow; F1 and recall are per host x 15 minutes, over the classes present:

| Model | Feed | FAR | Mean recall | Macro-F1 | Lowest class F1 |
|---|---|---:|---:|---:|---:|
| V8 | `span` | 0.0100 | 0.461 | 0.502 | 0.304 |
| V9 | `span` | 0.0277 | 0.977 | 0.681 | 0.392 |
| V9 + gate | `span` | 0.0096 | 0.915 | 0.718 | 0.421 |
| V9 + gate | `erspan` | 0.0095 | 0.867 | 0.706 | 0.427 |

Per-class F1 of V9 + gate on `span`: C2 0.98, exfiltration 0.70, recon 0.55, lateral movement 0.42. Full output: [checkpoints/v9/netTest_results.txt](checkpoints/v9/netTest_results.txt) (gated results are labelled `v9g`).

Limits:

- The gate was chosen on `netPilot1`, but after false alarms on the test runs had been inspected. The 0.0096 FAR needs confirmation on a fresh capture.
- The gate does nothing without EDR, and it hides scans that a person starts by hand on a workstation.
- Production FAR is about 0.0005 (weighted, without the gate), on the same morning as the production training windows, so it is not an independent check.
- Weights alone are not enough: set `ANC_SIDECAR` to the output directory of `scripts/edr_anc_deep.py`. `score_caps.py` reads the path from `policy.json`.
- The lab modules that the scripts need were added with V1. The capture generator is left out because it contains lab passwords.

```bash
gh release download v9.0.0 -R johnwtt/chainv2-moe-experts -p "chainmoe-v9-modernbert.tar.gz"
sha256sum -c checkpoints/v9/SHA256SUMS.txt
tar -xzf chainmoe-v9-modernbert.tar.gz
```

## Pre-Trained Modular V4 Checkpoint + Plug-in Specialists (`v4.0.0` Release)

The frozen 149M `ModernBERT-base + ChainMoE` V3 backbone, all Modular V4 neural specialist plugins (`388 KB` each), the pure network-only `c2_net_cadence.pkl` C2 Beacon Specialist (**`85.22%` Real C2 Beacon Recall at `0.13%` FAR**, **`86.96%–87.83%`** in union), and `entTLS1` evaluation JSONs are published as GitHub Release `v4.0.0` (`533 MB`, SHA-256 in [checkpoints/v4/SHA256SUMS.txt](checkpoints/v4/SHA256SUMS.txt)):

```bash
gh release download v4.0.0 -R johnwtt/chainv2-moe-experts -p "chainmoe-v4-modular-modernbert.tar.gz"
tar -xzf chainmoe-v4-modular-modernbert.tar.gz
```

> **Reproducibility note**: Always export `BERT_EDR=0` (or import `bert_v2_eval` before `ent_bert`) when scoring V3/V4 checkpoints so tokenization matches training.

### V4 Holdout Highlights (`entTLS1`, `Tier-1 LightGBM + Hybrid V3+V4 + c2_net_cadence`)

| Component | Split | FAR | `REAL_C2` | `brute` | `exploit` | `l2` | `recon` | `lat_mov` | `exfil` | `mean_recall` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Tier-1 + Hybrid V3+V4` | `span` | **0.0047** | 0.5652 | **1.000** | **1.000** | 0.999 | 0.938 | 0.769 | 0.636 | **0.8020** |
| `Tier-1 + Hybrid V3+V4` | `erspan` | **0.0055** | — | **1.000** | **1.000** | 0.999 | 0.938 | 0.769 | **0.818** | **0.8223** |
| `c2_net_cadence` plug-in | `span` | **0.0013** | **0.8522** | — | — | — | — | — | — | — |

## Pre-Trained V2 Checkpoint (`v2.0.0` Release)

The pre-trained 149M `ModernBERT-base + ChainMoE` V2 weights (`weights.pt`, tokenizer, `policy.json`, and `entTLS1` evaluation JSON) are published as a GitHub Release asset (`531 MB`, SHA-256 in [checkpoints/v2/SHA256SUMS.txt](checkpoints/v2/SHA256SUMS.txt)):

```bash
gh release download v2.0.0 -R johnwtt/chainv2-moe-experts -p "chainmoe-v2-modernbert-base.tar.gz"
tar -xzf chainmoe-v2-modernbert-base.tar.gz
```

## Tests

```bash
PYTHONPATH=scripts:. python3 -m unittest discover -s tests -p "test_*.py" -v
```

Lab telemetry, checkpoints, and credentials are stored separately and excluded via `.gitignore`.
