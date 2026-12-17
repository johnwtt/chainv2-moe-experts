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
