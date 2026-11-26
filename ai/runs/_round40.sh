#!/usr/bin/env bash
# Round 40: hand ClickMission the depot's pad cell, not the depot's centre.
#
# r39 fixed the wrench (network event) and left one failure: a vehicle sent to
# the Service Depot parked 1.4 cells out with cash in the bank and flat HP.
# Root cause in `commands_game.cpp`: the mission branch used
# `target_entry.o->coordinates()` — the building's centre cell — as the click
# target, so the drive stopped on the footprint edge.  `Mission::Repair` now
# asks the building where this docker may stand
# (`AbstractClass::GetDestination(docker)`) and drives to that cell, logging
# `dock src=0x.. target=0x.. at=(x,y,z)`.
#
# Criterion (pre-registered, 3 arms env1/env2/env5, arctic_circle, 2000 steps):
#   P1  no arm presses the Service Depot before the Battle Lab (regression)
#   P2  >=1 arm has an accepted vehicle press whose tracked vehicle later
#       samples distance <= 1.5 cells from the depot
#   P3  >=1 arm has a docked vehicle whose HP is strictly higher within 300
#       decisions of the press (the fix under test; cash at press is logged)
#   P4  >=1 wrench press settles state=2 code=0 AND that structure's HP is
#       strictly higher within 300 decisions (regression from r39)
#   P5  >=2/3 arms finish with >=3 static defenses and pairwise spread >=6 cells
#   P6  >=2/3 arms show >=3 distinct idle-army post cells at the last sample
#   P7  every arm reaches decision 1800 (no early exit / no crash)
# Informational: `dock src=... at=(x,y,z)` from each instance's poc_result.txt.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=7049ea864a4bacd066113fb18b711d1a
MAP=arctic_circle
STEPS=2000
RUN=r40
cd "$AI" || exit 1

if tasklist 2>/dev/null | grep -qi "gamemd-spawn"; then
  echo "RESIDUAL_PROCESS"; exit 1
fi
for INST in env1 env2 env5; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

for INST in env1 env2 env5; do
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R40 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r40_read.py
