#!/bin/bash
# target10 (2026-10-22) read: the army never existed and the posture wasted it.
#   * env3 pressed [HOWI] Howitzer 181 times in 880 decisions.  rulesmd says
#     TechLevel=-1, the engine refused every order, and the 32 units that died
#     at 550 were GI and IFV: the bank went to a button that cannot produce.
#   * env3 attacked at 32 vs ~22 mobile at step 550, was down to 6 by 650, and
#     the Computer's wave took the base at 880.
#   * env5 fought at 25-30 units from step 600 to 1704 with the bank pinned at
#     825-1911, below INVEST_RESERVE, so `produce-reinvest` never fired; the
#     army stood on the base cell under DEFEND while refineries died on flanks.
#
# THE CHANGES UNDER TEST (teacher + test suite):
#   1. Purchases skip any catalog name whose rulesmd TechLevel < 0 (six rows,
#      Howitzer the one that was reachable).
#   2. Production floor 400 instead of INVEST_RESERVE: income converts while it
#      is still small; the mask already nets unpaid queue orders.
#   3. MINER_CAP 4 and MINER_RESERVE 1000: four miners and two refineries are
#      the target economy by step 1200.
#   4. build-scale is affordable per item (cost + 400) instead of requiring a
#      6000 bank that production now never leaves behind.
#   5. A mobile enemy inside BASE_THREAT_CELLS is ATTACKed, not saluted with a
#      DEFEND walk to the base cell (env5: 25 units home, two refineries lost).
#   6. ATTACK_RATIO 2.0: target10 env3's 32-vs-22 raid is no longer a raid.
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0,
# md5 406943897aba300b8f0ad354eca653e3, arms as target9/target10:
#   env3 arctic_circle  env5 dry_heat  env4 dry_heat  env1 arctic_circle
#
# Verdicts:
#  109. Dead buttons are gone: zero `DAGGER_PRESS ... item=Howitzer` presses in
#       every log, and no `illegal` growth attributed to it.
#  110. Production is continuous: in >= 3 episodes the DAGGER_STATE army count
#       (mobile minus miners) is >= 25 at step 1200; no episode shows 5
#       consecutive DAGGER_STEP samples with teacher=SCOUT/NOOP while
#       DAGGER_STATE money >= 1000 and fac=0.
#  111. Economy scales: >= 2 episodes list 2 refineries and >= 3 miners in
#       DAGGER_STATE by step 1200.
#  112. Raiders die: in an episode with enemy_near > 0, a later DAGGER_DEF shows
#       it lower after `attack-raider`; no episode loses > 40% of its buildings
#       between consecutive samples while army >= 15.
#  113. Survival: >= 2 episodes reach step 3000 without a DAGGER_TERMINAL loss;
#       >= 1 reaches 6000 without one.
#  114. Wins >= 1 at 6000 decisions.
#  115. Iron rules: zero executed HARVEST orders, <= 2 dog presses per episode,
#       no DAGGER_OPENING_TIMEOUT, no DEAD_INSTANCE, no DAGGER_RESTART before a
#       DAGGER_TERMINAL.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target11
EPS=2
STEPS=6000
ARMS=${ARMS:-"env3:arctic_circle env5:dry_heat env4:dry_heat env1:arctic_circle"}

echo "===== teacher_${TAG} preflight $(date) ====="
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 0 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
echo "compile=OK"
"$PY" env/_commander_teacher_test.py || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    echo "===== ${TAG} ${INST} ep=${EP} exit=$? =====" >> "$LOG"
  done
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
