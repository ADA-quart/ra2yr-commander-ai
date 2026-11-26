#!/bin/bash
# Is the army aiming at the Computer at all?
#
# build6 ended 0/8 with the enemy never losing a structure (DAGGER_TERMINAL
# buildings_by_house: 40/31, 44/31, 47/30, 22/2, 34/2, 38/2, 35/3 -- only ever
# growing).  The press diagnostics showed why the target set was junk:
#
#   DAGGER_PRESS ... house_ptrs=['0xe3a090', '0x0', '0x0', '0x0']
#
# The shared-memory house table fills only the current player's row, so
# `_enemy_targets`'s Neutral/Special name filter never sees a pointer and
# cannot fire.  With the map effectively discovered, target_slots held every
# tree, civilian and oil derrick: DAGGER_DEF read enemy=66 at step 0 on a map
# whose only neutral structures are four oil derricks, and the nearest one sat
# 15.3 cells from the base -- the army's ATTACK orders went at props.
#
# THE CHANGE UNDER TEST (teacher only, one channel):
#   A. `_enemy_targets` keeps only houses that own at least one type with both
#      a positive cost and a prerequisite (what both sides can actually field);
#      props declare neither or are absent from the catalog.
#   B. `base_threat` counts only mobile enemies: a structure never walks in, so
#      on a knife-fight map where the AI's 40 buildings reach within ten cells
#      the old test made DEFEND permanent and the army never left the base cell.
#   C. DAGGER_DEF prints enemy_bld so the target set is visible per step.
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0,
# md5 406943897aba300b8f0ad354eca653e3: env3/env5/env4/env1 (same arms as build6,
# so the DAGGER_DEF and terminal lines compare episode-for-episode).
#
# Verdicts:
#   77. The target set is the Computer: at step 0 `enemy_bld` is 5-8 (its
#       prebuilt base) and `enemy` is below build6's 66/40 by a wide margin --
#       i.e. props are gone, not merely outranked.
#   78. The army reaches the enemy: `attack-visible-target` fires and
#       `d_enemy_min` for mobile contacts drops below build6's 15.3 within the
#       first 500 decisions in >= 4 of 8 episodes.
#   79. The enemy loses structures: some episode's terminal `buildings_by_house`
#       AI column is below its own peak, or a win.  This is the decisive one --
#       build6 was 0/8 on it.
#   80. The base survives the opening: first shrink of the `bld=` list happens
#       after step 400 in >= 4 of 8 (build6 env1 lost the yard by step 300).
#   81. Wins >= 1 at 6000 decisions (not required for 79, but this is the goal).
#   82. Iron rules: zero executed HARVEST orders, no DAGGER_OPENING_TIMEOUT, no
#       DEAD_INSTANCE, no DAGGER_RESTART before a DAGGER_TERMINAL.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=target7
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
