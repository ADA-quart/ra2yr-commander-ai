#!/usr/bin/env bash
# r36 probe (single arm, env5, 1400 decisions): why did no structure heal?
#
# r35 pressed the wrench 69 times in env5 while 3-4 own buildings stayed under
# 75% HP from decision 900 to 1750.  But r35's `ok` only means "enqueued and
# not already settled as an error" -- it is the first decision's race read, not
# the fast bridge's verdict.  This probe records DAGGER_REPAIR with the real
# target pointer/HP, the ring return code one decision later
# (DAGGER_REPAIR_CODE), and the tracked HP every 50 decisions
# (DAGGER_REPAIR_HP).
#
# Criterion: >=1 wrench press and >=1 depot press with their settled
# state/code logged; then either HP rises (mechanic works, r35 measured
# nothing) or code != 0 / HP flat (mechanic refused -> fix the DLL branch).
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=9fd0c0e8f4b14065598cdced3a3ca45d
INST=env5
MAP=arctic_circle
STEPS=1400
RUN=r36
cd "$AI" || exit 1

"$PY" runs/_instance_guard.py --instance "$INST" --clean || {
  echo "GUARD_BUSY $INST"; exit 1; }
m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
[ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }

LOG="runs/${RUN}_${INST}.out.log"
: > "$LOG"
echo "===== R36 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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
RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.75 RA2_REPAIR_MIN_MONEY=500 \
  "$PY" -u env/dagger_commander.py \
  --instance "$INST" --map "$MAP" --exec teacher \
  --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
  --ai-difficulty 0 --handicap 0 \
  --scenario none --frame-skip 10 \
  --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1

grep -E "^DAGGER_REPAIR(_CODE|_HP)? " "runs/${RUN}_${INST}.out.log" | head -40
