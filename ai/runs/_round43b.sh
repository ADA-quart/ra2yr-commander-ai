#!/usr/bin/env bash
# Round 43b (diagnostic): what Mission does the engine hold on a vehicle that
# was sent to the Service Depot?  r41 (Move) and r42 (Enter) both parked it
# 1.4 cells out with flat HP, so the distance cannot tell "order completed as a
# move" from "depot took it into Repair".  The DLL's field probe (mode 3) reads
# the live TechnoClass mission -- the same accessor the observation already
# uses -- plus the probe's own code (24 = object in limbo).
# Not a criterion batch: the only measurement is the mission trace.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=535eebf96c576a11e7dfd8615c179d6d
MAP=arctic_circle
STEPS=2000
RUN=r43b
cd "$AI" || exit 1
if tasklist 2>/dev/null | grep -qi "gamemd-spawn"; then
  echo "RESIDUAL_PROCESS"; exit 1
fi
for INST in env2 env5; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done
for INST in env2 env5; do
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R43 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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
  RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.85 RA2_REPAIR_MIN_MONEY=500 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait
for INST in env2 env5; do
  echo "== $INST"
  grep -E "DAGGER_REPAIR|DAGGER_MISSION" "runs/${RUN}_${INST}.out.log" | tail -25
done
