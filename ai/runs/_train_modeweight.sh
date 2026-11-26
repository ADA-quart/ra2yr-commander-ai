#!/usr/bin/env bash
# bc6: one variable vs bc5 -- the mode head gets inverse-frequency class weights
# (--balance-mode) while --no-balance keeps the sampler and every other head on
# the natural distribution.  Same corpus split, epochs, batch, lr, seed set.
# Gate is pre-registered in docs/route-2026.md (第七轮); do not edit after reading.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TRAIN=runs/abl/train_bc5.npz
cd "$AI" || exit 1
[ -f "$TRAIN" ] || { echo "NO_TRAIN $TRAIN"; exit 2; }
[ -f runs/bc5_prior_s2.pt ] || { echo "NO_BC5_BASELINE"; exit 2; }
echo "===== BC6 TRAIN $(date '+%H:%M:%S') train=$TRAIN seeds=0,1,2"
for S in 0 1 2; do
  "$PY" -u env/train_commander_bc_v2.py --data "$TRAIN" \
    --out "runs/bc6_prior_s${S}.pt" --epochs 8 --batch-size 8 \
    --lr 3e-4 --no-balance --balance-mode --rule-card none --seed "$S" \
    > "runs/_bc6_prior_s${S}.out.log" 2>&1 &
done
wait
echo "===== BC6 DONE $(date '+%H:%M:%S')"
for S in 0 1 2; do
  echo -n "s$S ckpt="; ls -l "runs/bc6_prior_s${S}.pt" 2>/dev/null | awk '{print $5}'
  grep -a "Traceback\|Error" "runs/_bc6_prior_s${S}.out.log" | tail -2
done
