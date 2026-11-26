#!/usr/bin/env bash
# Round 48: r47 showed that releasing the wrench after 600 flat frames cuts the
# repairs that were working (P4 86% -> 20%) and still drained the bank.  The
# press now stays on while the structure is damaged and is released only when
# cash falls under RA2_REPAIR_MIN_MONEY (500), which also hides the wrench from
# the mask until the bank recovers.  This round checks that the heal is back and
# that the bank keeps paying for production.
#
# Criterion (pre-registered, 4 arms env1/env2/env5/env7, arctic_circle, 2600
# steps, AIDifficulty=0):
#   P4  >=2/4 arms with >=3 structure presses have a rise ratio >=0.5, and all
#       presses in those arms landed with state=2 code=0
#   P4b >=2 rising arms show cash falling somewhere in a press window
#   P4c measured, not gating: woffs per arm (should be small; a large count
#       means the bank sat under the floor and the wrench flapped) and the
#       minimum cash at a repair sample (production also spends, so this is
#       read next to the press windows, not as a gate)
#   P7  no silent stop: every arm reaches decision 2500 or logs an episode end
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
STEPS=2600
RUN=r48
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
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== R48 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r46_read.py "$RUN" "${INSTS[@]}"
