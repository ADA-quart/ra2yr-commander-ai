#!/bin/bash
# Can the army remove structures now that it is composed for it and attacks the
# front of the base instead of the yard behind it?
#
# Probe evidence (2026-10-22, env5):
#   probe1 clicked ATTACK on the *yard*: ring state OK, units took
#   Mission_Attack, the strike group stalled 7.8 cells from it, hp 1000 flat for
#   400 decisions, group wiped.
#   probe2 attack-moved the army onto the *nearest* structure (a sentry gun
#   56.7 cells out), re-issuing every 10: d_min 1.0, hp 400 -> 371 -> 345 ->
#   240 -> ... -> 107 in 30 decisions, then the AI pushed the group back,
#   repaired the gun 107 -> 400 and rebuilt.  So structures ARE damageable and
#   the object-click path is not the blocker -- target choice and army
#   composition are.
#
# THE CHANGES UNDER TEST (teacher + adapter):
#   1. Dog policy per the user's ruling: at most DOG_CAP=2 live dogs, only
#      before frame DOG_EARLY_FRAME (scouting + engineer picket); dogs are out
#      of `_combat_slots` and out of every ATTACK group in the adapter.
#   2. `_structure_score` gate: a purchase that does < MIN_PURCHASE_DPS to every
#      structure armour (Wood/Steel/Concrete) is never an army buy.  This is
#      what kept Chrono Commando (2000, Verses 0 vs buildings) and the dog in.
#   3. `_attack_priority` = structures before units, nearest to the ARMY first
#      (not to the own base), and ATTACK on a building is an attack-move onto
#      its cell (the object click stalls at the edge of a crowded base).
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0,
# md5 406943897aba300b8f0ad354eca653e3, same arms as target7/target8:
#   env3 arctic_circle  env5 dry_heat  env4 dry_heat  env1 arctic_circle
#
# Verdicts:
#   96. Dogs are a picket: <= 2 `DAGGER_PRESS ... item=Attack Dog` per episode
#       and zero after decision 1500.
#   97. No structure-blind army purchases: zero `Chrono Commando` presses.
#   98. The army damages structures: enemy_bld_hp drops between consecutive
#       DAGGER_DEF samples in >= 2 episodes.
#   99. A structure is destroyed: enemy_bld falls below an earlier sample in
#       >= 2 episodes (target7/target8: 0/8 and 0/8).
#  100. Wins >= 1 at 6000 decisions.
#  101. Iron rules: zero executed HARVEST orders, no DAGGER_OPENING_TIMEOUT, no
#       DEAD_INSTANCE, no DAGGER_RESTART before a DAGGER_TERMINAL.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target9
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
