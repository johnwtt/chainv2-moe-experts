# Linux Deployment Guide — ChainMoE Modular V4 (ModernBERT-base 149M)

Production deployment guide for running the **3-Tier Enterprise IDS/EDR Cascade** (`Tier-1 LightGBM` $\to$ `Tier-2 ModernBERT-base + Modular V4 Specialists` $\cup$ `c2_net_cadence`) on Ubuntu 22.04 / 24.04 LTS for 1,000+ hosts.

---

## 1. Hardware & OS Prerequisites

| Component | Minimum (Lab / 100–300 Hosts) | Production (1,000+ Hosts) |
|---|---|---|
| **OS** | Ubuntu 22.04 / 24.04 LTS (x86_64) | Ubuntu 22.04 / 24.04 LTS (x86_64) |
| **GPU** | 1× NVIDIA Tesla T4 (16 GB VRAM) | 2× NVIDIA L4 / A10G (24 GB VRAM) |
| **CPU** | 8 vCPU (Tier-1 LightGBM + `c2_net_cadence` runs at `340k–410k` flows/s on 4 threads) | 16+ vCPU |
| **RAM** | 16 GB | 32–64 GB |
| **Disk** | 20 GB free (code + 575 MB backbone + plugins) | 100+ GB NVMe (with ClickHouse) |
| **Drivers** | NVIDIA Driver `>= 535`, CUDA `12.x` | NVIDIA Driver `>= 535`, CUDA `12.x` |

Verify GPU & CUDA first:
```bash
nvidia-smi
```

---

## 2. Clone Repo & Install Python Environment

```bash
sudo apt-get update && sudo apt-get install -y git python3-venv python3-pip curl tar gh

git clone https://github.com/johnwtt/chainv2-moe-experts.git /opt/chainmoe-v4
cd /opt/chainmoe-v4

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# PyTorch with CUDA 12.1+
pip install torch --index-url https://download.pytorch.org/whl/cu121

# ModernBERT requires transformers >= 4.48
pip install "transformers>=4.48.0" lightgbm numpy pandas scikit-learn
pip install -e .
```

Verify ModernBERT loads cleanly:
```bash
python3 -c "import torch, transformers, chainv2_moe; print('CUDA:', torch.cuda.is_available(), 'TF:', transformers.__version__)"
```

---

## 3. Download Pre-Trained Modular V4 Weights (`v4.0.0` Release)

Pull the `533 MB` release bundle (frozen 149M V3 `ModernBERT-base` backbone + 4× `388 KB` Modular V4 neural specialists + `c2_net_cadence.pkl` + `policy.json`) and verify SHA-256:

```bash
cd /opt/chainmoe-v4
mkdir -p models && cd models

gh release download v4.0.0 -R johnwtt/chainv2-moe-experts \
  -p "chainmoe-v4-modular-modernbert.tar.gz" \
  -p "SHA256SUMS.txt"

sha256sum -c SHA256SUMS.txt
tar -xzf chainmoe-v4-modular-modernbert.tar.gz
```

Expected layout under `/opt/chainmoe-v4/models/`:
```text
entTLS1_chainMoE_v3_modernbert_c2_exp80.checkpoint/
├── weights.pt                  # 572 MB frozen ModernBERT-base + ChainMoE V3 backbone
├── policy.json                 # calibrated global_threshold + specialist_thresholds
└── tokenizer*.json             # ModernBERT tokenizer
entTLS1_chainMoE_v4_modular.specialists/
├── c2_tasking_beacon.{pt,json} # 388 KB neural specialist plugin
├── exfiltration.{pt,json}      # 388 KB neural specialist plugin
├── exploitation.{pt,json}      # 388 KB neural specialist plugin
├── lateral_movement.{pt,json}  # 388 KB neural specialist plugin
└── c2_net_cadence.{pkl,json}   # 854 KB pure network-cadence C2 Beacon plugin (85.2% real C2 @ 0.13% FAR)
```

---

## 4. Environment Configuration (`/etc/chainmoe-v4.env`)

> **CRITICAL (`BERT_EDR=0`)**: Always set `BERT_EDR=0` (and import `bert_v2_eval` before `ent_bert`) when scoring V3/V4 checkpoints so flow text tokenization matches training bit-for-bit.

Create `/etc/chainmoe-v4.env` (locked down to `600`):
```bash
sudo tee /etc/chainmoe-v4.env > /dev/null << 'EOF'
BERT_EDR=0
IDSLAB_CH_HOST=127.0.0.1
IDSLAB_CH_PORT=9000
IDSLAB_CH_USER=idslab
IDSLAB_CH_PASSWORD=CHANGE_ME
CHAINMOE_CKPT=/opt/chainmoe-v4/models/entTLS1_chainMoE_v3_modernbert_c2_exp80.checkpoint
CHAINMOE_PLUGINS=/opt/chainmoe-v4/models/entTLS1_chainMoE_v4_modular.specialists
EOF
sudo chmod 600 /etc/chainmoe-v4.env
```

Initialize the optional closed-loop RL feedback table in ClickHouse:
```bash
clickhouse-client -u idslab --password "$IDSLAB_CH_PASSWORD" --query "
CREATE TABLE IF NOT EXISTS idslab_ml.rl_feedback (
    ts DateTime64(3, 'UTC') DEFAULT now64(3),
    capture LowCardinality(String),
    row_id UInt64,
    policy_version LowCardinality(String),
    state_json String,
    action UInt8,
    analyst_label LowCardinality(String),
    reward Float32
) ENGINE = MergeTree()
ORDER BY (capture, ts, row_id)"
```

---

## 5. Production Inference Architecture (1,000+ Hosts)

1. **Tier-1 CPU Pre-Filter (`Tier1PreFilter`, LightGBM)**:
   - Runs at `340k–410k` flows/s on 4 CPU threads.
   - Sheds `~63–64%` of obvious benign flows at `99.93%` attack pass-through recall, with mandatory bypass whenever `edr_anc_out == 1` or `edr_rem_anc == 1`.
2. **Tier-2 Frozen ModernBERT-base + Modular V4 Specialists (GPU)**:
   - Runs only on flows passing Tier-1 (`batch_size=256`, FP16 `torch.autocast`).
   - Combines v3 global gate + v3 built-in `exploitation` head (`100%`) + Modular V4 `388 KB` plug-in heads (`c2_tasking_beacon`, `exfiltration`, `lateral_movement`).
3. **Parallel Network-Cadence C2 Specialist (`c2_net_cadence.pkl`, CPU)**:
   - Computes strictly causal `900s` rolling `(src_ip, dst_ip, dst_port)` periodicity & payload-uniformity features (`deque(maxlen=64)` — zero IP/port/EDR shortcuts).
   - Catches `edr_seen=0` and slow-rate TLS C2 beacons (`85.2%` standalone / `87.0–87.8%` in union at `0.13%` FAR).

Run a batch scoring pass:
```bash
cd /opt/chainmoe-v4
source .venv/bin/activate
set -a && source /etc/chainmoe-v4.env && set +a

PYTHONPATH=scripts:. python3 scripts/ent_compose_v4_cascade.py \
  --v3-ckpt "$CHAINMOE_CKPT" \
  --v4-plugins "$CHAINMOE_PLUGINS" \
  --out /var/log/chainmoe-v4/latest_eval.json \
  --train ent/benignTLS3/span ent/benignHeavy1/span ent/entA/span ent/entB/span \
  --test ent/entTLS1/span
```

---

## 6. Systemd Service Unit (Daemonized Deployment)

Create `/etc/systemd/system/chainmoe-v4-ids.service`:
```ini
[Unit]
Description=ChainMoE Modular V4 Enterprise IDS/EDR Scoring Service
After=network-online.target docker.service
Wants=network-online.target

[Service]
Type=simple
User=chainmoe
Group=chainmoe
WorkingDirectory=/opt/chainmoe-v4
EnvironmentFile=/etc/chainmoe-v4.env
Environment="PYTHONPATH=/opt/chainmoe-v4/scripts:/opt/chainmoe-v4"
ExecStart=/opt/chainmoe-v4/.venv/bin/python3 -u /opt/chainmoe-v4/scripts/ent_compose_v4_cascade.py \
  --v3-ckpt ${CHAINMOE_CKPT} \
  --v4-plugins ${CHAINMOE_PLUGINS} \
  --out /var/log/chainmoe-v4/eval.json \
  --train ent/benignTLS3/span ent/benignHeavy1/span ent/entA/span ent/entB/span \
  --test ent/entTLS1/span
Restart=on-failure
RestartSec=10
LimitNOFILE=65535

[Install]
WantedBy=multi-user.target
```

Enable & monitor:
```bash
sudo useradd -r -s /usr/sbin/nologin chainmoe || true
sudo mkdir -p /var/log/chainmoe-v4 && sudo chown -R chainmoe:chainmoe /var/log/chainmoe-v4 /opt/chainmoe-v4
sudo systemctl daemon-reload
sudo systemctl enable --now chainmoe-v4-ids.service
journalctl -u chainmoe-v4-ids.service -f
```

---

## 7. Hot-Adding a New Attack Specialist (< 60s, Zero Backbone Retrain)

Because the 149M ModernBERT backbone is frozen, adding a brand-new specialist (e.g., `ransomware` or `dns_tunnel`) never modifies existing heads (zero catastrophic forgetting):

```python
from chainv2_moe import SpecialistRegistry

reg = SpecialistRegistry.load_dir("/opt/chainmoe-v4/models/entTLS1_chainMoE_v4_modular.specialists", device="cuda")
# emb_pos, emb_neg, emb_cal_benign are 768-dim frozen ModernBERT CLS embeddings
meta = reg.fit_specialist("ransomware", emb_pos, emb_neg, emb_cal_benign, cal_q=0.9985, epochs=15)
reg.save_specialist("/opt/chainmoe-v4/models/entTLS1_chainMoE_v4_modular.specialists", "ransomware")
print("Hot-loaded specialist:", meta)
```

---

## 8. Quick Verification Test (< 1 min)

Run the full unit test suite (specialist registry, zero-forgetting, causal C2 cadence, Tier-1 + RL cascade):
```bash
cd /opt/chainmoe-v4
source .venv/bin/activate
PYTHONPATH=scripts:. python3 -m unittest tests/test_chainv2_v4_registry.py tests/test_c2_cadence.py -v
```
Expected: `Ran 4 tests ... OK`.
