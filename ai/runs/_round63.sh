#!/usr/bin/env bash
# Round 63: gather the column before it enters the base ring.
#
# r62 (4 arms, 6000 decisions) landed the Prism Tank purchase (peak 6/5/9 on
# env2/5/7) but not one standoff press fired (presses stand=0 on all four).
# Two measured causes:
#   1. `_standoff_cell` measured the Prism share over the whole map group, so a
#      strung-out tail (20 units 60+ cells back) kept it at 0.33/0.11 -- never
#      0.4.  r62 tail: every press hit `dmin=9..21 dmed=23..74`.
#   2. More basic: the presses themselves happened with the column spread over
#      40+ cells -- the head hit the wall alone.  env2 s1575 `dmin=9 dmed=23`
#      with army 34 -> 19 in fifty decisions; the yard stayed on 1000 HP.
#
# The change under test (env/commander_teacher.py):
#   * `_standoff_cell` counts the share over the leading 24 cells only (min 3,
#     0.25), so the visible front does not need the whole map to qualify;
#   * when the median is further than SIEGE_STAGE_AT (18) from the yard, press
#     a staging ring 16 cells out first, so the column gathers before contact.
#
# Criteria (pre-registered, AIDifficulty=0, arctic_circle, HSJJ_SIEGE=1):
#   S1 >=2 arms field >=3 Prism Tanks at once   (r62: 6/5/9, PASS)
#   M1 >=2 arms press the yard at dmed <= 18     (r62 lowest: 23)
#   S2 >=1 arm brings the yard below 900 HP      (r62: 1000 x4)
#   X1 >=1 arm wins (DAGGER_TERMINAL kind=2 or enemy_bld 0)
#   X2 >=2 arms end with enemy_bld <= 5
#   X3 no silent stop: every arm reaches 5900 decisions or logs an episode end
#   X4 reported: own/enemy structures, army, prism peak, yard low HP, decisions
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=6000
RUN=r63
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
  echo "===== R63 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r63_read.py "$RUN" "${INSTS[@]}"
