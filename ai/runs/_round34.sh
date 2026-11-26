#!/usr/bin/env bash
# Round 34: build-order fix -- the Service Depot insurance no longer fires
# before the Airforce HQ, and the expansion/produce rules leave TECH_RESERVE
# in the bank while the siege chain is incomplete.
#
# Criterion (pre-registered):
#   P1  no arm presses Allied Service Depot before it presses the Airforce HQ
#   P2  >=2/3 arms press the Airforce HQ by decision 950 (the un-fixed watch
#       game's step) -- the fix must be visible in the opening, not by luck
#   P3  >=1 arm presses the Battle Lab by decision 1600
#   P4  informational: no arm ends before 900 (no opening regression)
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
MAP=arctic_circle
STEPS=1600
RUN=r34
cd "$AI" || exit 1

for INST in env1 env2 env5; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

for INST in env1 env2 env5; do
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R34 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.0 RA2_STRIKE_HOLD_FRAMES=900 \
  RA2_UNREACHABLE_SAMPLES=12 RA2_POCKET_LEGACY=0 \
  RA2_WITHDRAW_OUTMATCHED=0 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE=1 \
  RA2_PRISM_GEO=1 RA2_PRISM_TARGET=3 \
  RA2_DEPLOY_POSTURE=1 RA2_DEPLOY_MAX_HOLD=200 \
  RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=0 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

"$PY" runs/_r34_read.py
