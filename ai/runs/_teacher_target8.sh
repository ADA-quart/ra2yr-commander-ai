#!/bin/bash
# Can the army actually remove a structure -- and the Construction Yard first?
#
# target7 fixed the target set (props are gone: enemy=25-29 / enemy_bld=6-9 at
# step 0 instead of build6's 66) but the terminal data shows the Computer never
# lost one structure: enemy_bld rose monotonically in every episode (env1
# 7->38, env4 6->18, env3 8->42) while our army stood at its base (env1
# d_army_med 49.6 at step 750) and enemy *units* fell 25 -> 10.  Nearest-target
# first fed the army into whatever walked closest; a base that keeps its yard
# rebuilds what is razed, so the yard is the only target that ends the race.
#
# THE CHANGE UNDER TEST (teacher only):
#   `_attack_priority` = Construction Yard, then War Factory/Barracks/Refinery,
#   then any structure, then units; distance only breaks ties inside a tier.
#   DAGGER_DEF also prints enemy_bld_hp and enemy_yard, so this batch separates
#   "target choice is still wrong" (hp flat) from "ATTACK does not land on a
#   structure" (yard targeted, hp flat) from success (hp drops / yard 0).
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0,
# md5 406943897aba300b8f0ad354eca653e3, same arms as target7:
#   env3 arctic_circle  env5 dry_heat  env4 dry_heat  env1 arctic_circle
#
# Verdicts:
#   83. ATTACK lands on structures: enemy_bld_hp drops between consecutive
#       DAGGER_DEF samples in >= 1 episode (a structure was damaged).
#   84. The yard is the target: enemy_yard reaches 0 at least once in >= 1
#       episode, or enemy_yard's first sample is >= 1 and `attack-visible-target`
#       fires while it stands.
#   85. The Computer cannot simply rebuild: in >= 2 episodes enemy_bld is not
#       monotonic -- it falls below an earlier sample.
#   86. The base survives the opening: first shrink of the `bld=` list after
#       step 400 in >= 4 of 7 complete episodes (target7: 7/7, build6: 0/8).
#   87. Wins >= 1 at 6000 decisions.
#   88. Iron rules: zero executed HARVEST orders, no DAGGER_OPENING_TIMEOUT, no
#       DEAD_INSTANCE, no DAGGER_RESTART before a DAGGER_TERMINAL.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target8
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
