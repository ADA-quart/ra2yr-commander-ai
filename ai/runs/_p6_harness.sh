#!/usr/bin/env bash
# #67 + P5 in-distribution free run.
#
# Both arms use eval_commander_v2_harness.py because it is the only v2 eval path
# that runs the scripted opening (env.opening_done) before handing control to the
# policy; eval_commander_v2.py starts an undeployed MCV, so nothing there can
# ever be produced (see EVAL_NO_BASE).  The harness is now also the collector's
# mask peer: prerequisite_map is passed, so group-only prerequisites no longer
# read as "met" from an empty base.
#
# Criterion, in order:
#   arm T (teacher): money must fall below Credits and bld must grow above the
#     opening's 5 -> the press path in this script really spends money.
#   arm P (commander_p5.pt): under the identical protocol, does the learned prior
#     spend, build and field an army at all?  This is the first run of P5 in a
#     state distribution the corpus covers.
# Protocol fixed to the historical A/B one: units 8 / AI 1 / AIDifficulty 0 /
# handicap 0 / scenario none / 1500 decisions / same seed.
set -u
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
cd "$AI"
COMMON="--steps 1500 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0 \
--scenario none --seed 123"

echo "=== arm T: teacher ==="
"$PY" env/eval_commander_v2_harness.py --policy teacher $COMMON \
  --report runs/p6_teacher.json > runs/p6_teacher.log 2>&1
echo "T rc=$? $(grep -c . runs/p6_teacher.log) lines"
tail -c 1200 runs/p6_teacher.log

echo "=== arm P: commander_p5.pt ==="
"$PY" env/eval_commander_v2_harness.py --policy ckpt \
  --model runs/commander_p5.pt $COMMON \
  --report runs/p6_p5.json > runs/p6_p5.log 2>&1
echo "P rc=$? $(grep -c . runs/p6_p5.log) lines"
tail -c 1200 runs/p6_p5.log
echo "=== P6_DRIVER_DONE ==="
