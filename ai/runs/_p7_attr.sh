#!/usr/bin/env bash
# P7: attribute P5's zero PRODUCE to the prior or to the mask.
#
# P6 arm P showed P5 spends and opens a base but never presses PRODUCE, then
# loses its whole base at step 406 with 7900 unspent.  "Collapsed prior" is
# only the right diagnosis if PRODUCE was legal while P5 abstained; if the mask
# rarely allowed it, rebalancing labels would fix nothing.  The harness now
# prints V2_HARNESS_LEGAL_ATTR, so this batch is the same two arms re-run with
# the counters added (protocol unchanged: env127, opening + prerequisite_map).
#
# Criteria (read LEGAL_ATTR, not the win rate):
#   arm P P5: produce_legal > 20% of decisions with chosen == 0 -> the prior is
#     collapsed (#97 seed + label recipe).  Small produce_legal -> the mask is
#     the defect (adapter PRODUCE legality gate), and the labels are innocent.
#   arm T reference: teacher PRODUCE chosen vs PRODUCE legal.
#
# Two hard lessons from the first two attempts, both encoded below:
#   * stopping the driver must stop the *script*, not just its current child --
#     TaskStop left the bash alive twice and it launched the next arm on top of
#     a fresh driver, so both arms wrote one log and the openings timed out.
#     Delete runs/_p7_armed to disarm; each arm re-checks it before launching.
#   * nothing else may launch a match while this runs.  The harness hardcodes
#     env127 and an overlapping run steals its relay.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
ARMED="$AI/runs/_p7_armed"
cd "$AI"
COMMON="--steps 1500 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0 \
--scenario none --seed 123"

if [ ! -f "$ARMED" ]; then
  echo "P7_DISARMED no $ARMED -- create it to start"
  exit 1
fi
"$PY" runs/_instance_guard.py --instance env127 || { echo "P7_BUSY abort"; exit 1; }

run_arm() {
  local tag="$1"; shift
  if [ ! -f "$ARMED" ]; then echo "P7_DISARMED before $tag -- stopping"; return 9; fi
  echo "=== P7 arm $tag ==="
  "$PY" env/eval_commander_v2_harness.py "$@" $COMMON \
    --report "runs/p7_${tag}.json" > "runs/p7_${tag}.log" 2>&1
  echo "arm $tag rc=$?"
  grep -a "V2_HARNESS_RESULT\|V2_HARNESS_LEGAL_ATTR\|MATCH_END\|OPENING_TIMEOUT" \
    "runs/p7_${tag}.log"
  return 0
}

run_arm p5 --policy ckpt --model runs/commander_p5.pt
[ $? -ge 9 ] && exit 9
run_arm teacher --policy teacher

echo "=== P7_DRIVER_DONE ==="
