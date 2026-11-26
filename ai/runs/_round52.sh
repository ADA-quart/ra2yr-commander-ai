#!/usr/bin/env bash
# Round 52: r51 showed where the army dies.  With the 1.5x door in place, the
# army leaves on one legal push (env1 at 2250: 21300 vs 14100), the pocket test
# then finds nothing beatable, and the committed army has neither a target nor
# a recall -- DAGGER_STEP at 2350/2400 reads exec=SCOUT/MOVE while 16 and then
# 9 units stand 15-26 cells out.  WITHDRAW_OUTMATCHED already implements the
# missing branch but shipped off (r32a, one game per arm).  This round pairs it:
#   env1 / env5  RA2_WITHDRAW_OUTMATCHED=1
#   env2 / env7  control (0)
# Every arm keeps the 1.5x attack floor and the r49 air ring.
#
# Criterion (pre-registered, 6000 steps, AIDifficulty=0, arctic_circle):
#   U1 at least one withdraw arm logs reason=withdraw-outmatched (mechanism,
#      not outcome) in DAGGER_STEP
#   U2 withdraw arms hold >=15 mobile at decision 2600 (r51: env1 10, env5 8)
#   U3 withdraw arms' structure count at 3000 is not below their r51 value
#      (r51: env1 2, env5 3; read from the same DAGGER_DEF line)
#   U4 >=1 arm is alive at decision 4000 (r51 best: env2 3604)
#   U5 no silent stop: every arm reaches 5900 or logs an episode end
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=6000
RUN=r52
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
  case "$INST" in
    env1|env5) EXTRA="RA2_WITHDRAW_OUTMATCHED=1";;
    *)         EXTRA="RA2_WITHDRAW_OUTMATCHED=0" ;;
  esac
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R52 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
  env \
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.5 RA2_STRIKE_HOLD_FRAMES=900 \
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

"$PY" runs/_r51_read.py "$RUN" "${INSTS[@]}"
