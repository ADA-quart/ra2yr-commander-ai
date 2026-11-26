#!/usr/bin/env bash
# Round 50: r49 fixed the air reaction (all four criteria PASS, structures at
# 1800 went 11/18/17/8 -> 24/22/21/26) but every arm still died, and the logs
# show two separate leaks:
#   * the army leaves at parity around decision 800-1000 and is gone by 1200
#     (env1 23 -> 3, env5 28 -> 6, env7 26 -> 3) with the enemy untouched;
#   * the bank sits at 5-6K all game with both war factories busy (fac=2
#     busy=2 queued=2), while the Computer fields 60 units by 1800.
# One knob at a time cannot separate those, so this round tests one fix per
# leak on two arms each, every arm compared against its own r49 run:
#   FACTORY arms (env2/env5): RA2_FACTORY_BANK=3000 RA2_FACTORY_MAX=4
#   ATTACK  arms (env1/env7): RA2_ATTACK_FLOOR=1.5 (no away push at parity)
#
# Criterion (pre-registered, 2600 steps, AIDifficulty=0, arctic_circle):
#   Q1 ATTACK arms keep >=15 mobile at decision 1200 (r49: env1 3, env7 3)
#   Q2 FACTORY arms reach army value >= 1.25x their r49 value at 1800
#      (r49 atk_val: env2 16600, env5 5000 -> 20750 / 6250)
#   Q3 >=2 arms are still standing at 2600 with >=15 own structures
#   Q4 no arm's structure count at 1800 drops below its r49 value
#   P7 no silent stop: every arm reaches 2500 or logs an episode end
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=2600
RUN=r50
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
    env1|env7) EXTRA="RA2_ATTACK_FLOOR=1.5" ;;
    *)         EXTRA="RA2_FACTORY_BANK=3000 RA2_FACTORY_MAX=4" ;;
  esac
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R50 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
  env \
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.0 RA2_STRIKE_HOLD_FRAMES=900 \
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

"$PY" runs/_r50_read.py "$RUN" "${INSTS[@]}"
