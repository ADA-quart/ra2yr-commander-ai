#!/usr/bin/env bash
# Round 44 (diagnostic): which cell makes a Repair-ordered vehicle actually dock?
#
# r43b left the vehicle at cell (83,219) for a depot whose object cell is
# (84,220) -- the depot's location is the north-west corner of its foundation
# (BuildingClass::GetPlacementRect uses location as the rect origin), so
# (83,219) is diagonally outside the 3x3 footprint.  rulesmd makes the west
# column impassable (NumberImpassableRows=1), so the pad is the east two
# columns; the order was naming the anchor cell, which no unit can stand on.
# A player's click names the pad cell under the cursor, so this run sends the
# Repair(20) order with explicit coordinates on the pad.  Offsets are rotated
# per press and carried in the press reason (why=repair-vehicle[dx,dy]); the
# start offset differs per arm so six arms cover the seven cells sooner.
#
# Not a criterion batch.  Measurement: per press, the parked cell and whether
# the tracked vehicle's HP is strictly higher within 300 decisions.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=535eebf96c576a11e7dfd8615c179d6d
MAP=arctic_circle
STEPS=2600
RUN=r44p
INSTS=(env1 env2 env3 env5 env6 env7)
STARTS=(0 1 2 3 4 5)
cd "$AI" || exit 1

if tasklist 2>/dev/null | grep -qi "gamemd-spawn"; then
  echo "RESIDUAL_PROCESS"; exit 1
fi
for INST in "${INSTS[@]}"; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

for i in "${!INSTS[@]}"; do
  INST=${INSTS[$i]}
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R44 ${INST} start=${STARTS[$i]} ${MAP} $(date '+%H:%M:%S') =====" \
    >> "$LOG"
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
  RA2_DOCK_PROBE=1 RA2_DOCK_PROBE_START=${STARTS[$i]} \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

"$PY" runs/_r44_dock.py "$RUN" "${INSTS[@]}"
