#!/bin/bash
# Chain the no-RETURN teacher verification onto env127 (one game at a time).
cd /c/Projects/hsjj/ai || exit 1
LOG=runs/teacher_noreturn.out.log
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

while [ ! -f runs/eval_v2_teacher_groupfix_arctic_s124.json ]; do
  sleep 20
done
sleep 25

for SEED in 123 125; do
  echo "===== EPISODE noreturn arctic s=$SEED =====" >> "$LOG"
  RA2_REWARD_BUILD_BONUS=0 "$PY" env/eval_commander_v2_harness.py \
    --policy teacher --map arctic_circle --steps 1500 --units 8 \
    --ai-players 1 --ai-difficulty 0 --handicap 0 --scenario none \
    --seed "$SEED" \
    --report "runs/eval_v2_teacher_noreturn_arctic_s$SEED.json" >> "$LOG" 2>&1
done
echo "===== NORETURN DONE =====" >> "$LOG"
