#!/bin/bash
# Defence trace (task #45/#47 follow-up): every 50 decisions DAGGER_DEF prints
#   bld=        own standing buildings
#   enemy=      visible enemy objects (Neutral/Special dropped)
#   enemy_near= visible enemies within 12 cells of the base cell
#   d_enemy_min nearest enemy -> base, cells
#   army=       own mobile combat units (harvesters excluded, never ordered)
#   army_near=  of those, how many within 12 cells of the base
#   d_army_med= median army-unit distance to the base
# Falsifiable question: when a building dies, is the field force home or away?
# "away" => recall radius / home guard is the dead link.  "home" => the army is
# standing next to the raid and losing, which is an combat/compounding problem,
# not a movement problem.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG="${1:-guard1}"
STEPS="${2:-2500}"
run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  RA2_REWARD_BUILD_BONUS=0 "$PY" env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 --scenario none --frame-skip 10 \
    --out "runs/dagger_${TAG}_${INST}_ep1.npz" >> "$LOG" 2>&1
  echo "===== ${TAG} ${INST} DONE =====" >> "$LOG"
}
run_worker env2 arctic_circle &
run_worker env4 dry_heat &
wait
echo "===== ${TAG} DONE ====="
