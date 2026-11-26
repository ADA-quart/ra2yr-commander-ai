#!/usr/bin/env bash
# Round 45: the dock cell is fixed (anchor + (1,1)) and support structures are
# placed inside the defense ring instead of on the frontier.
#
# r44 aimed at every foundation cell in turn: the vehicle only healed on
# anchor + (1,1) (env7 200->232->392->600 with cash falling, env5 237->300), so
# the order now always names that cell, recomputed from the live object row
# because a destroyed depot is rebuilt on a new anchor.  The same round showed
# the depot being rebuilt four times after shelling -- `place_pending` ranked
# every non-defense structure farthest-first, so the depot went to the frontier
# and the lab behind it (the user's complaint).  Support structures now take the
# band just inside the defense ring (6.0), farthest from each other.
#
# Criterion (pre-registered, 4 arms env1/env2/env5/env7, arctic_circle, 2800
# steps, AIDifficulty=0):
#   P1  no arm stands a Service Depot before a Battle Lab (teacher order
#       radar -> lab -> depot; measured arms must show both)
#   P2  >=1 arm has a vehicle repair press whose tracked vehicle is sampled
#       on/next to the pad (<=1.0 cell from the named cell)
#   P3  >=2/4 arms heal a docked vehicle: HP strictly higher within 300
#       decisions of the press
#   P4  >=1 arm has a wrench press settle state=2 code=0 AND that structure's
#       HP strictly higher within 300 decisions
#   P5  >=2/4 arms finish with >=3 static defenses, pairwise spread >=6 cells
#   P6  >=2/4 arms show >=3 distinct idle-army post cells at the last sample
#   P7  all arms reach decision 2600 (no crash / early exit)
#   P8  >=2/4 arms, at the last sample holding both a depot and a lab, have
#       both within 5.5 cells of the Construction Yard (placement fix)
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=535eebf96c576a11e7dfd8615c179d6d
MAP=arctic_circle
STEPS=2800
RUN=r45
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
  echo "===== R45 ${INST} ${MAP} $(date '+%H:%M:%S') =====" >> "$LOG"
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

"$PY" runs/_r45_read.py "$RUN" "${INSTS[@]}"
