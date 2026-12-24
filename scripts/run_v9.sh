#!/usr/bin/env bash
# v9 = v8 recipe with correct Caldera labels: entCaldera1 removed, netTrain1 (process labels, benign management agents)
# added as focus run, 8-level ancestor feature, no exploitation specialist (its threshold only gave false alarms).
# Trains once netTrain1 is captured, labelled and loaded; scores netTest1 once that is loaded. (Claude)
set -u; cd /home/darkweb/idslab
PY=/home/darkweb/graphids_research/venv/bin/python3; W=prodbenign/win; CK=ent/results/chainMoE_v9.checkpoint
export PYTHONPATH=$PWD/.pyoverlay_tf48:$PWD IDSLAB_CH_PASSWORD=$(cat ~/.idslab_ch_pw) ANC_SIDECAR=ent/anc8
CAPS=$1   # pid of run_net_captures.sh
waitok(){ until grep -q "^OK $1 " run_net_captures.log; do grep -q "FAILED\|LOWDISK" run_net_captures.log && { echo "CAPTURE_CHAIN_FAILED"; exit 1; }
  kill -0 "$CAPS" 2>/dev/null || { sleep 5; grep -q "^OK $1 " run_net_captures.log || { echo "CAPTURE_CHAIN_GONE"; exit 1; }; }; sleep 30; done; }
waitok netTrain1
nice -n10 $PY edr_anc_deep.py netTrain1 || { echo ANC_FAILED; exit 1; }
T=""
for r in benignTLS1 benignTLS2 benignTLS3 benignHeavy1 entA entB entC entD entE_art_audit entE_breach1 entE_breach2 \
  entE_caldera_audit entE_dyn_atk1_ws23 entE_full_caldera_atk2_ws26 pilot1 entSim_1M_10to1 entSim_C2_all netTrain1; do
  T="$T ent/$r/span ent/$r/erspan"; done
nice -n10 $PY -u ent_chainmoe_v2.py ent/results/chainMoE_v9.json --train $T --extra-attack-caps capR8 capR9 \
  --test ent/netPilot1/span ent/netPilot1/erspan --encoder answerdotai/ModernBERT-base --attack-per-batch 20 --mitigate \
  --load-aug 16 --load-share 0.5 --edr-dropout 0.15 --long --clean-cal --seed 42 \
  --specialists c2_tasking_beacon exfiltration lateral_movement --benign-n 200000 --attack-cap 4000 \
  --focus-runs netTrain1 --focus-share 0.5 --blank-edr-captures ent/entSim \
  --prod-train $W/w0734.csv $W/w0745.csv --prod-cal $W/w0800.csv
rc=$?; echo "EXIT $rc"; [ $rc = 0 ] || exit 1
nice -n10 $PY -u prod_score.py $CK prodbenign/clean_v9.scores.csv.gz $W/w0800.csv $W/w0815.csv $W/w0830.csv
waitok netTest1
nice -n10 $PY edr_anc_deep.py netTest1
for v in v8 v9; do nice -n10 $PY -u score_caps.py ent/results/chainMoE_$v.checkpoint ent/netTest1/span ent/netTest1/erspan; done
nice -n10 $PY eval_f1.py ent/results/chainMoE_v[89].netTest1_*span.scores.csv.gz --json ent/results/v9_f1.json
echo V9_ALL_DONE
