#!/usr/bin/env bash
# Round 61: name the building when the head is already at the wall.
#
# r60 (4 arms, 6000 decisions) fixed the recall self-lock (env1 withdraw 131 ->
# 17, env2's first siege presses) and env7 pressed the enemy yard from hp 1000
# to 850 while walking its ground route 27 -> 5.  What stopped the other three
# was the adapter's march waypoint: _march_cell starts from the army's *median*
# cell, so a strung-out column gets a destination a full MARCH_STEP ahead of
# the median.  env1 s1050 pressed `dmin=9 dmed=26 c=40,167 p=71` with 18 units:
# the waypoint stood 9 cells from the yard -- outside Grizzly range (5), inside
# the base guns -- and the ground route went 71 -> 88 while the army fell
# 18 -> 12.
#
# The change under test is one gate (env/native_commander_adapter.py): when the
# leading unit is within CONTACT_CELLS (12) of the structure, name the
# structure's own cell and let the engine's attack-move engage, rather than a
# waypoint the median has not reached yet.
#
# Criteria (pre-registered, AIDifficulty=0, arctic_circle, HSJJ_SIEGE=1) --
# unchanged from r60 so the two rounds are comparable:
#   W1 withdraw-outmatched <= 10 decisions per arm        (r60: 17/0/10/25)
#   W2 >=2 arms press the yard at ground route <= 20      (r60: 71/97/68/27)
#   W3 >=1 arm moves the yard below 900 HP                (r60: 850, env7)
#   X1 >=1 arm wins (DAGGER_TERMINAL kind=2 or enemy_bld 0)
#   X2 >=2 arms end with enemy_bld <= 5
#   X3 no silent stop: every arm reaches 5900 decisions or logs an episode end
#   X4 reported: own/enemy structures, army, yard low HP, decisions
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=6000
RUN=r61
INSTS=(env1 env2 env5 env7)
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

for INST in "${INSTS[@]}"; do
  EXTRA="HSJJ_SIEGE=1"
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R61 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
  env \
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.4 RA2_STRIKE_HOLD_FRAMES=900 \
  RA2_WITHDRAW_OUTMATCHED=1 \
  RA2_UNREACHABLE_SAMPLES=12 RA2_POCKET_LEGACY=0 \
  RA2_AIR_THREAT_CELLS=30 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE=1 \
  RA2_PRISM_GEO=1 RA2_PRISM_TARGET=3 \
  RA2_DEPLOY_POSTURE=1 RA2_DEPLOY_MAX_HOLD=200 \
  RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=0 \
  RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.85 RA2_REPAIR_MIN_MONEY=500 \
    env $EXTRA \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

"$PY" runs/_r60_read.py "$RUN" "${INSTS[@]}"
