#!/usr/bin/env bash
# Round 53: r52 proved two things.  The withdraw branch is real (env1 logged
# 9 presses, held 65 mobile at 2600 and lived to 4488 versus 2980 in r51), and
# the army never touched the enemy's base: DAGGER_DEF shows enemy_bld_hp frozen
# at 30950 from 2600 to 4488 while every DAGGER_ATK carries bld=0.  The one
# teacher path that attacks a structure is the siege branch, and it is behind
# HSJJ_SIEGE, which none of r48-r52 set.
#
# This round turns the siege on for two arms and leaves two as control, with
# the attack door moved to 1.4 on every arm because r52 env1 peaked at
# 27800 vs 19150 (1.45x) and could not press.  Withdraw stays on everywhere.
#   env1 / env2  HSJJ_SIEGE=1
#   env5 / env7  HSJJ_SIEGE=0 (control)
#
# Criterion (pre-registered, 6000 steps, AIDifficulty=0, arctic_circle):
#   W1 a siege arm logs an ATTACK whose bld=1 and whose tname is a construction
#      yard, and enemy_bld_hp falls below its previous sample at least once
#      (the mechanism r52 lacked entirely)
#   W2 >=2 arms are alive at decision 4000
#   W3 >=2 arms hold structures at 2600 at least equal to their own r52 value
#      (r52: env1 14, env2 2, env5 1, env7 4)
#   W4 no silent stop: every arm reaches 5900 or logs an episode end
#   A win is reported, not gated.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=6000
RUN=r53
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
    env1|env2) EXTRA="HSJJ_SIEGE=1";;
    *)         EXTRA="HSJJ_SIEGE=0" ;;
  esac
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R53 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r51_read.py "$RUN" "${INSTS[@]}"
