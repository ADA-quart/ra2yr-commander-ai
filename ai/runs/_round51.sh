#!/usr/bin/env bash
# Round 51: r50 separated the two leaks.  The 1.5x attack floor stopped the
# hand-over of the army (army at 1200: env1 44, env7 49, versus 3 and 3 in r49)
# and env1 held 13 structures at 2597 instead of dying at 2469.  The factory
# arms were not a fair test: they kept the 1.0x floor and threw their army away
# again (env5 army 2 at 1000) before production could matter.
#
# This round gives every arm the 1.5x floor and splits only production:
#   env2 / env5  RA2_FACTORY_BANK=3000 RA2_FACTORY_MAX=4
#   env1 / env7  control (bank 6000, 2 factories)
# Length is 6000 decisions, the acceptance horizon for AIDifficulty=0.
#
# Criterion (pre-registered, 6000 steps, AIDifficulty=0, arctic_circle):
#   S1 every arm holds >=15 structures at decision 3000
#   S2 >=1 arm holds >=25 structures at decision 6000
#   S3 >=1 arm wins (DAGGER_OUTCOME verdict=win)
#   S4 no silent stop: every arm reaches 5900 or logs an episode end
#   Production and army value at 3000/6000 are reported, not gated: two
#   instances per configuration are not a randomized A/B.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=6000
RUN=r51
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
    env1|env7) EXTRA="";;
    *)         EXTRA="RA2_FACTORY_BANK=3000 RA2_FACTORY_MAX=4" ;;
  esac
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R51 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
  env \
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.5 RA2_STRIKE_HOLD_FRAMES=900 \
  RA2_UNREACHABLE_SAMPLES=12 RA2_POCKET_LEGACY=0 \
  RA2_WITHDRAW_OUTMATCHED=0 RA2_AIR_THREAT_CELLS=30 \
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
