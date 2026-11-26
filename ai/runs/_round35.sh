#!/usr/bin/env bash
# Round 35: build order radar -> lab -> depot, the sidebar wrench, depot
# docking, and the home ring (defenses + idle army posts).
#
# Criterion (pre-registered, 3 arms env1/env2/env5, arctic_circle, 1800 steps):
#   P1  no arm presses the Service Depot before the Battle Lab
#   P2  >=2/3 arms have an accepted wrench press (group=ALL, ok=True,
#       commands>0) and the tracked target's HP reads strictly higher within
#       300 decisions; arms where no structure ever dropped under 75% HP and no
#       press was legal are reported NOT-EXERCISED, not failed
#   P3  >=1 arm has an accepted depot press (group=SLOT) whose vehicle HP rises
#       within 300 decisions; same NOT-EXERCISED rule when no depot stood
#   P4  >=2/3 arms finish with >=3 static defenses and a pairwise spread of at
#       least 6 cells (a ring, not a corner pile)
#   P5  >=2/3 arms show >=4 idle combat units within 18 cells of the base and
#       at least 3 distinct occupied cells at the last DAGGER_GUARD sample
#   P6  no arm ends before decision 1500 (no opening regression)
# Informational: press counts, repair-eligible samples, game verdict.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=9fd0c0e8f4b14065598cdced3a3ca45d
MAP=arctic_circle
STEPS=1800
RUN=r35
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
  echo "===== R35 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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
  RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.75 RA2_REPAIR_MIN_MONEY=500 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

"$PY" runs/_r35_read.py
