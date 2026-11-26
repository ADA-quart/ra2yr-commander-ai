#!/bin/bash
# Tactical-gate verification (base-threat DEFEND + mass-gated ATTACK) on env127.
cd /c/Projects/hsjj/ai || exit 1
LOG=runs/teacher_tactics.out.log
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

: > "$LOG"
for SEED in 123 125; do
  echo "===== EPISODE tactics arctic s=$SEED =====" >> "$LOG"
  RA2_REWARD_BUILD_BONUS=0 "$PY" env/eval_commander_v2_harness.py \
    --policy teacher --map arctic_circle --steps 1500 --units 8 \
    --ai-players 1 --ai-difficulty 0 --handicap 0 --scenario none \
    --seed "$SEED" \
    --report "runs/eval_v2_teacher_tactics_arctic_s$SEED.json" >> "$LOG" 2>&1
done
echo "===== TACTICS DONE =====" >> "$LOG"
