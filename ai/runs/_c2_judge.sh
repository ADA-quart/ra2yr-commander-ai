#!/bin/bash
# Stage C judging instrument: pure evaluation, no weight updates, engine verdicts.
#
# Until today the only closed-loop eval (`env/eval_commander_v2.py`) was pinned to
# env127:14648, never placed a building and never said win or loss -- it printed
# accepted/rejected command counts.  So it measured the queue, not the match: every
# building the policy bought went to limbo and stayed there, and a 6000-decision
# run had no outcome to report.  It now takes `--instance`, presses
# `place_pending` every 12 decisions on its own loop, prints EVAL_STATE/EVAL_TERMINAL
# (SHM `terminal_seq`/`terminal_kind`, the same signal task #50 wired up) and aborts
# on a frozen frame (EVAL_DEAD_INSTANCE) or a scenario reload (EVAL_RESTART).
#
# TWO CORRECTIONS TO THIS SCRIPT, both from measurements taken after it was written:
#   1. ARMS.  It used env1/env2/env126/env127.  env126 (build4) logged 15
#      `connect failed` on WS port 14647, 2x DAGGER_OPENING_TIMEOUT and exit=5
#      without ever attaching; env127 (build5, 2026-10-22 ~02:26) reached
#      `connect failed (try 8/15)` with 0 DAGGER_PRESS.  A dead arm is not a
#      missing data point, it is a match that silently measures nothing while the
#      scoreboard still divides by it.  Working arms this session: env1 env2 env3
#      env4 env5.  Default here is env1/env2 for the prior and env3/env4 for the
#      trained policy; env127 is left for the single-long-match batch only, where
#      its bench role matters and the 0-press risk is visible as a failed verdict
#      instead of a blank cell.
#   2. VERDICT NUMBERS.  This batch used to claim 66-70, which build5 (#66-70),
#      build6 (#71-76), bc2 (#81-86) and long3h (#76-80) also claim.  Verdict ids
#      are how a fail gets traced back to a batch, so they are globally unique
#      here: c2judge is #90-95.
#
# WHAT JUDGES GOAL ITEM (3) IS THE POLICY, NOT THIS BATCH'S PREDECESSOR: the c1
# PPO run was trained through a pre-fix adapter and capped its episodes at 2000
# decisions (`--decision-limit 2000`), so it cannot produce 6000-decision evidence
# even when evaluated correctly.  Its checkpoint stays here only as an old baseline
# row; the pass line is read off the c2 arms.
#
# ARMS (override with BC=/PPO=/ARMS=; 6000 decisions ~16 min at ~6.2 dec/s):
#   env1  BC prior   diff=0   env2  BC prior   diff=2
#   env3  c2 policy  diff=0   env4  c2 policy  diff=2
#
# Verdicts:
#   90. Every match prints `EVAL_TERMINAL ... verdict=win|loss`.  A match that ends
#       at the step limit with no terminal signal is not evidence of anything --
#       that is how four long6k episodes were scored as draws on 2026-10-21.
#   91. BUILD works in this channel too: at least one `EVAL_STATE bld=` above the
#       opening count and `placed>0`.  If bld never moves while
#       `COMMANDER_V2_EVAL_RESULT` shows BUILD presses, placement is broken here
#       specifically (no RA2Env involved) and build4's answer was env-only.
#   92. No `EVAL_DEAD_INSTANCE` and no `EVAL_RESTART` in any match.
#   93. Scoreboard: wins per arm.  Passing line for item (3) is stable wins vs
#       diff=0 plus at least one win vs diff=2; a 0/1 on each arm means neither the
#       BC prior nor the policy can win yet, and the route is more stage-C training,
#       not a fix to the harness.
#   94. Economy is not frozen: `money=` must move between consecutive EVAL_STATE
#       lines in the first 500 decisions.  Flat money with idle miners is the
#       task-#42 failure, and the harvester iron rule means the only legitimate
#       fix is never ordering a miner.
#   95. The decision count actually reaches the claimed length: the last
#       `EVAL_STATE step=` must be >= 6000 for an arm scored as a win.  An arm that
#       "won" at step 700 is build4's death, not a long-match win, and item (3)
#       asks for 6000+ decision matches specifically.
#
# TODO before the first real use of the teacher as an arm: eval_commander_v2.py is
# model-only (`--model` is required) so it cannot run the rule teacher, while
# dagger can.  A teacher arm at diff=0 is the cheap upper bound for item (3) -- if
# the rules cannot beat the easy computer at 6000 decisions, a policy distilled from
# them cannot either, and that answer costs one match instead of a training run.
# Blocked by: do not edit eval_commander_v2.py while a dagger/PPO batch is live,
# because dagger_commander.py:35 imports `choose` from it and the next episode's
# fresh process would pick up a half-tested change.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=c2judge
STEPS=${STEPS:-6000}
BC=${BC:-runs/commander_bc2.pt}
PPO=${PPO:-runs/commander_ppo_c2_env3.pt}
ARMS=${ARMS:-"env1:$BC:0:bc env2:$BC:2:bc env3:$PPO:0:ppo env4:$PPO:2:ppo"}

echo "===== ${TAG} preflight $(date) ====="
for A in $ARMS; do
  i=$(echo "$A" | cut -d: -f1)
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
for A in $ARMS; do
  f=$(echo "$A" | cut -d: -f2)
  [ -f "$f" ] || { echo "MISSING-MODEL-$f"; exit 1; }
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 0 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/eval_commander_v2.py env/actions.py || exit 1
echo "compile=OK"

run_match() {
  local INST=$1 MODEL=$2 DIFF=$3 LABEL=$4
  local LOG=runs/eval_${TAG}_${LABEL}_diff${DIFF}_${INST}.out.log
  : > "$LOG"
  echo "===== ${TAG} ${LABEL} ${INST} model=${MODEL} diff=${DIFF} =====" >> "$LOG"
  RA2_PLACE_DEBUG=1 "$PY" -u env/eval_commander_v2.py \
    --model "$MODEL" --instance "$INST" --steps "$STEPS" --state-every 100 \
    --units 8 --ai-players 1 --ai-difficulty "$DIFF" --handicap 0 \
    --scenario none >> "$LOG" 2>&1
  echo "===== ${TAG} ${LABEL} ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MODEL DIFF LABEL <<< "$A"
  run_match "$INST" "$MODEL" "$DIFF" "$LABEL" &
done
wait
echo "===== C2_JUDGE DONE $(date) ====="
