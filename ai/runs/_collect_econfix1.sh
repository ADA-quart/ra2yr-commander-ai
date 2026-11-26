#!/bin/bash
# B: re-collect teacher-only expert data on the fixed-economy teacher.
# 4 instances in parallel, 2 full episodes each, one map per pair so the
# outcome is reported per map instead of averaged across two very different
# 238x238 boards.  One python process per episode: in-place restart is known
# to lose the opening 3/3 times.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG=econfix1

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in 1 2; do
    echo "===== DAGGER ${INST} ${MAP} ep=${EP} =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 "$PY" env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps 1500 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
  done
  echo "===== DAGGER ${INST} DONE =====" >> "$LOG"
}

run_worker env1 arctic_circle &
run_worker env2 arctic_circle &
run_worker env3 dry_heat &
run_worker env4 dry_heat &
wait
echo "===== B COLLECT DONE ====="
