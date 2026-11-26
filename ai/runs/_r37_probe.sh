#!/usr/bin/env bash
# r37 probe (2 arms, env1 + env5, 1600 decisions): does the wrench heal, and
# does a vehicle sent to the depot actually dock?
#
# r36 (env5, 1400) settled the depot command: 15/15 presses came back
# state=OK code=0, so `ClickMission(Mission::Repair, depot)` is accepted.  It
# did not settle the building wrench -- that match never dropped a structure
# under 75% HP, so the teacher never pressed it.
#
# RA2_REPAIR_HP=0.95 makes any scratch enough to press, so this run must
# produce building presses.  Vehicle HP rows now carry (ptr, pressed, hp,
# strength, is_vehicle, distance_to_depot): a flat HP at distance 0 is a dock
# that refuses to repair, a flat HP at distance >2 is a vehicle still driving.
#
# Criterion: >=1 building wrench press per arm with its settled code logged;
# code=0 and HP rising within 300 decisions = mechanic works, code!=0 or flat
# HP at distance 0 = the branch is wrong and its code says which check failed.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=9fd0c0e8f4b14065598cdced3a3ca45d
MAP=arctic_circle
STEPS=1600
RUN=r37
cd "$AI" || exit 1

for INST in env1 env5; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

for INST in env1 env5; do
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R37 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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
  RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.95 RA2_REPAIR_MIN_MONEY=500 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

for INST in env1 env5; do
  echo "== ${INST} =="
  echo "building presses: $(grep -c 'group=ALL' "runs/${RUN}_${INST}.out.log")"
  echo "vehicle presses:  $(grep -c 'group=SLOT' "runs/${RUN}_${INST}.out.log")"
  echo "codes:            $(grep 'DAGGER_REPAIR_CODE' "runs/${RUN}_${INST}.out.log" | awk '{print $5, $6}' | sort | uniq -c | tr '\n' ' ')"
  grep "DAGGER_REPAIR_HP" "runs/${RUN}_${INST}.out.log" | tail -6
done
