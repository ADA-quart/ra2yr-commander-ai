#!/bin/bash
# Can the teacher survive the Computer's first wave long enough to keep a base?
#
# target9 (2026-10-22) lost 8/8 with one chain in every episode:
#   * 400  the army reached 23, cleared the old ATTACK_MASS of 12, and left the
#          base; 12 of 23 died by step 500 against ~22 visible Computer units
#          plus its base.
#   * 900  the Computer's wave met 15 defenders, took the War Factory first.
#   * 1000 the Construction Yard fell; legal=0 followed and 7200-7700 credits
#          could not buy a unit, let alone the rescue vehicle (its War Factory
#          prerequisite was gone).
#   * the dog rule was not enforced at the press: 181-247 refused presses per
#          episode, because _resolve_produce_probe read the concurrent spend as
#          delivery and _dog_count never reached two.
#
# THE CHANGES UNDER TEST (teacher + adapter):
#   1. Dogs are capped at two *presses* as well as two live dogs (adapter
#      DOG_PRESS_CAP; a third translate is rejected `dog-cap`), and the count is
#      printed as `dog_press=` next to live `dogs=`.
#   2. ATTACK needs 30 units *and* 1.25x the visible mobile enemy; the fixed
#      floor alone is what threw the target9 army away at 400.
#   3. build-role matches the factory role by the War Factory's name, so a
#      Service Depot answering the same prerequisite group no longer counts as
#      a vehicle factory and the factory is rebuilt when razed.
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0,
# md5 406943897aba300b8f0ad354eca653e3, arms as target9:
#   env3 arctic_circle  env5 dry_heat  env4 dry_heat  env1 arctic_circle
#
# Verdicts:
#  102. Dogs are a picket: <= 2 `DAGGER_PRESS ... Attack Dog` per episode, and
#       zero after decision 1500.  `dog_press` in DAGGER_DEF matches the log.
#  103. No early donation: no episode loses > 40% of its army between
#       consecutive DAGGER_DEF samples before step 800 (target9 env1: 23 -> 11).
#  104. The factory comes back: in an episode whose DAGGER_PROD `bld=` loses
#       'Allied War Factory', a later sample lists it again.
#  105. Structures take damage: enemy_bld_hp drops between consecutive samples
#       in >= 2 episodes, and enemy_bld falls below an earlier sample in >= 1.
#  106. Survival: >= 1 episode reaches step 3000 without a DAGGER_TERMINAL loss.
#  107. Wins >= 1 at 6000 decisions.
#  108. Iron rules: zero executed HARVEST orders, no DAGGER_OPENING_TIMEOUT, no
#       DEAD_INSTANCE, no DAGGER_RESTART before a DAGGER_TERMINAL.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target10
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
