#!/usr/bin/env bash
# Round 54: r53 turned the siege branch on and the yard was finally *named*
# (bld=1, tname=soviet_construction_yard, up to 17 presses in env1) but its HP
# never left 1000, because the march order is chosen by a BFS capped at
# MARCH_CELLS=24 and arctic_circle's bases sit on opposite shores of the
# central lake: the named cell (44,178) was 19 cells short of the yard, and
# the army's median distance to it stayed 26-36 for 1500 decisions.
#
# The adapter now builds a full-map ground-distance field from the target and
# each press advances MARCH_STEP=18 cells along that route.  This round runs
# the same four conditions as r53's siege arms so the comparison is direct.
#   env1 / env2 / env5 / env7  HSJJ_SIEGE=1
#
# Criterion (pre-registered, 4000 steps, AIDifficulty=0, arctic_circle):
#   V1 the yard itself takes damage: in >=2 arms the lowest HP logged for a
#      construction-yard press is strictly below the first HP logged for it
#      (r53: 0 of 2 arms, HP 1000 throughout)
#   V2 the press follows a route: in >=2 arms the logged ground-distance
#      suffix (-pN) of a later building press is at least 25 below the first
#      one, i.e. the army really got closer rather than re-naming the shore
#   V3 no silent stop: every arm reaches 3900 or logs an episode end
#   V4 reported, not gated: verdicts and structures at 2600
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=4000
RUN=r54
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
  echo "===== R54 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r54_read.py "$RUN" "${INSTS[@]}"
