# Linux deployment guide: ChainMoE V1

V1 scores NetFlow-style flow records in batches, one CSV file per time window. It needs one NVIDIA GPU.
The older cascade guide for V4 is [DEPLOY_LINUX.md](DEPLOY_LINUX.md).

## 1. Requirements

| Item | Tested with | Notes |
|---|---|---|
| OS | Ubuntu 24.04 LTS, x86_64 | Python 3.12 |
| GPU | NVIDIA Tesla T4, 16 GB | scoring uses about 3.4 GB; it refuses to start below 6.5 GB free or beside a job above 8 GB |
| Speed | about 130 flows/s on a shared T4 | large hosts are sampled, see step 4 |
| Disk | 2 GB for the environment's models, plus the PyTorch install | the release archive is 531 MiB |

Check the driver first: `nvidia-smi`.

## 2. Install

```bash
sudo apt-get update && sudo apt-get install -y git gh python3-venv
sudo install -d -o "$USER" /opt/chainmoe-v1
gh repo clone johnwtt/chainv2-moe-experts /opt/chainmoe-v1 -- --branch release/v1
cd /opt/chainmoe-v1
python3 -m venv .venv
. .venv/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-v1.txt
```

Use the branch `release/v1`, not the tag `v1.0.0`: the tag lacks files that `scripts/v10.py` imports and stops with
`ModuleNotFoundError: No module named 'run_local_4seen_gnngate'`. The checkpoint is the same.

These are the versions of the lab environment in which V1 was tested. The install commands themselves have not been run on a
fresh machine yet.

Do not upgrade `transformers` past 4.48.3 without repeating the checks: version 4.48 returns NaN for ModernBERT batches
with long padding, and `scripts/ent_hist.py` contains the fix for that version.

## 3. Get the checkpoint

```bash
mkdir -p models && cd models
gh release download v1.0.0 -R johnwtt/chainv2-moe-experts
sha256sum -c SHA256SUMS.txt
tar -xzf chainmoe-v1-modernbert.tar.gz      # creates chainmoe-v1/
cd ..
```

The first run also downloads the `answerdotai/ModernBERT-base` configuration and weights (about 600 MB) from Hugging Face,
because the model class starts from them. After that, `HF_HUB_OFFLINE=1` works.

## 4. Score a window

```bash
export HIST=1 PYTHONPATH=scripts:.
python3 scripts/v10.py prod models/chainmoe-v1 alerts.csv.gz window.csv --host-cap 1000
```

- `HIST=1` is required. V1 was trained with the flow history; without it the scores are wrong.
- Input columns: `IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, `L4_DST_PORT`, `PROTOCOL`, `FLOW_START` (epoch seconds) and the other NF-v2
  fields listed as `NETFLOW` in `scripts/mldb.py`. Missing numeric fields count as 0.
- Give it a full window of at least 10 to 15 minutes. The history looks back 10 minutes, so the first flows of a file have less context.
- `--host-cap N` scores every flow of a small host and N random flows of a busier one. Raise it to score everything.
- Output: one row per scored flow with `flag`, `pred_family`, the scores, and `weight` (true flows per scored flow).
- The log prints a value named `FAR`. It is the share of flagged flows, which is a false alarm rate only when the window is benign.

This path uses network data only. To use process data from the EDR, the flows must be in ClickHouse with the EDR columns;
prepare them with `edr_context.py`, `edr_lateral.py` and `ent_hist.py`, then run `scripts/v10.py score`.
Set `IDSLAB_CH_PASSWORD` in the environment, never in a file inside the repository.

## 5. Run it as a service

`/etc/systemd/system/chainmoe-v1@.service` scores `/var/lib/chainmoe/<name>.csv` when `chainmoe-v1@<name>` is started:

```ini
[Unit]
Description=ChainMoE V1 scoring of window %i
After=network-online.target

[Service]
Type=oneshot
User=chainmoe
WorkingDirectory=/opt/chainmoe-v1
Environment=HIST=1 PYTHONPATH=scripts:. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
ExecStart=/opt/chainmoe-v1/.venv/bin/python3 scripts/v10.py prod models/chainmoe-v1 /var/lib/chainmoe/%i.alerts.csv.gz /var/lib/chainmoe/%i.csv
Nice=10
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=/var/lib/chainmoe
```

```bash
sudo useradd --system --home /var/lib/chainmoe --create-home chainmoe
sudo systemctl daemon-reload
sudo systemctl start chainmoe-v1@window
journalctl -u chainmoe-v1@window
```

Run step 4 once as the `chainmoe` user without `HF_HUB_OFFLINE` so that the base model is in its cache.
The unit file is an example; it has been syntax-checked, not run in production.

## 6. Check the installation

```bash
cd tests && PYTHONPATH=../scripts:.. python3 check_ent_hist.py; cd ..      # prints OK and LINK_OK
```

## 7. Before you rely on it

- Retrain with benign traffic from your own network. The same design without production benign had 6.7% false alarms there.
- Alert when an EDR agent stops reporting. Without EDR data lateral movement is detected much less well (see README).
- To go back to an earlier model, keep its directory and point the command at it; V1 changes nothing outside its own directory.
