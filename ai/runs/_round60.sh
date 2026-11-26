#!/usr/bin/env bash
# Round 60: the push survives the value gate.
#
# r59 (4 arms, 6000 decisions) failed on the mechanism, not on the army size:
#   env1 withdraw-outmatched=131 decisions, siege route 119 -> 94 -> 66 while
#        pressing, then back to 155 by step 1450; yard hp 1000 after 124
#        presses.  The recall rule sat ABOVE the attack rules and its own
#        precondition (committed and not may_attack) is exactly the state the
#        siege branch exists for, so it was self-sealing: recall -> no attack
#        press -> still outmatched -> recall.
#   env7 withdraw=56, env5 33, env2 2 with zero siege presses at all.
#   Every arm ended with the enemy on 37-46 structures and us on 1-5.
#
# The change under test is one rule move (env/commander_teacher.py): withdraw
# now sits below every attack rule, so an army that can still press keeps
# pressing; _strike_target already drops a target that neither closes nor
# bleeds, so a dead push still ends.
#
# Criteria (pre-registered, AIDifficulty=0, arctic_circle, HSJJ_SIEGE=1):
#   W1 withdraw-outmatched <= 10 decisions per arm        (r59: 131/2/33/56)
#   W2 >=2 arms press the yard at ground route <= 20      (r59: 66/97/63)
#   W3 >=1 arm moves the yard below 900 HP                (r59: 1000 x4)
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
RUN=r60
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
  echo "===== R60 ${INST} ${MAP} ${EXTRA} $(date '+%H:%M:%S') =====" >> "$LOG"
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
