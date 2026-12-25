#!/usr/bin/env bash
# v10 training: v9 recipe + flow history, recon specialist, threshold floor, repaired process chains. (Claude)
# Usage: run_v10.sh <name> <netTrain runs...>   Scores production windows and the dev captures netTest1/netTest2 only;
# netTest3 is scored once, by hand, with the final model.
set -u; cd /home/darkweb/idslab
PY=/home/darkweb/graphids_research/venv/bin/python3; W=prodbenign/win; N=$1; shift; CK=ent/results/$N.checkpoint
export HIST=${HIST:-1} V10_BATCH=${V10_BATCH:-32} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$PWD/.pyoverlay_tf48:$PWD
export IDSLAB_CH_PASSWORD=$(cat ~/.idslab_ch_pw) ANC_SIDECAR=ent/anc8r OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
fail(){ echo "V10_FAILED $1"; exit 1; }
for r in "$@"; do [ -f ent/hist16/${r}_erspan.npy ] || nice -n10 $PY ent_hist.py $r || fail "hist $r"; done
T=""
for r in benignTLS1 benignTLS2 benignTLS3 benignHeavy1 entA entB entC entD entE_art_audit entE_breach1 entE_breach2 \
  entE_caldera_audit entE_dyn_atk1_ws23 entE_full_caldera_atk2_ws26 pilot1 entSim_1M_10to1 entSim_C2_all "$@"; do
  T="$T ent/$r/span ent/$r/erspan"; done
nice -n10 $PY -u v10.py train ent/results/$N.json --train $T --extra-attack-caps capR8 capR9 \
  --test ent/netPilot1/span ent/netPilot1/erspan --encoder answerdotai/ModernBERT-base --attack-per-batch 10 --mitigate \
  --load-aug 16 --load-share 0.5 --edr-dropout 0.15 --long --clean-cal --seed 42 --epochs 2 \
  --specialists c2_tasking_beacon exfiltration lateral_movement recon_scan --benign-n 200000 --attack-cap 4000 \
  --focus-runs "$@" --focus-share 0.8 --blank-edr-captures ent/entSim \
  --prod-train $W/w0734.csv $W/w0745.csv --prod-cal $W/w0800.csv || fail train
echo "V10_TRAINED $(date -u +%FT%TZ)"
nice -n10 $PY -u v10.py score $CK ent/netTest1/span ent/netTest1/erspan ent/netTest2/span ent/netTest2/erspan || fail score
nice -n10 $PY -u v10.py prod $CK prodbenign/$N.scores.csv.gz $W/w0815.csv $W/w0830.csv || fail prod
echo "V10_DONE $(date -u +%FT%TZ)"
