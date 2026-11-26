#!/usr/bin/env bash
# c3 policy judge: 4-arm long match through the collector channel (the one with the
# opening script and prerequisite_map, i.e. the only evaluator that has produced
# valid games this session).  Same arms/flags as _bc5_eval.sh so the bc5 numbers
# stay comparable, but STEPS=6000 because the acceptance line is stated in
# 6000-decision matches.
#
# RUN THIS ONLY AFTER ppo_c3 is DONE: env3/env4 are training arms until then and
# _instance_guard.py will refuse a busy instance.
#
# Verdicts (c3judge is #108-113, unique across batches):
#  108. Every arm prints DAGGER_TERMINAL ... verdict=win|loss. No terminal line = no
#       evidence (that is how four long6k games were scored as draws on 2026-10-21).
#  109. BUILD survives in this channel: DAGGER_DEF bld= above the opening 5, placed>0.
#  110. No dead instance: every arm reaches DAGGER_DEF step=6000 or a terminal line;
#       an arm that stops logging before 1000 is a harness failure, not a loss.
#  111. Win criterion: at least one DAGGER_TERMINAL verdict=win with step >= 6000.
#       This is the goal-facing line; a win at step 700 is the old build4 death.
#  112. Learner still produces: the policy's exec= counts include PRODUCE presses
#       (bc5's signature was zero) and are not one repeated button.
#  113. Economy not frozen: money moves between consecutive DAGGER_DEF lines.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle env2:dry_heat env3:arctic_circle env5:dry_heat"
STEPS=${STEPS:-6000}
MODEL=${MODEL:-runs/commander_ppo_ppo_c3_env3.pt}
cd "$AI" || exit 1

say() { echo "===== C3JUDGE $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT model=$MODEL"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("C3JUDGE_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
[ -f "$MODEL" ] || { say "MODEL_MISSING $MODEL"; exit 1; }
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" || { say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS arms=4"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/c3ev_${INST}.out.log
  : > "$LOG"
  echo "===== C3JUDGE ${INST} ${MAP} steps=${STEPS} exec=learner model=${MODEL} =====" >> "$LOG"
  RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec learner --model "$MODEL" \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/c3ev_${INST}.npz" >> "$LOG" 2>&1
  echo "===== C3JUDGE ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/c3ev_${INST}.out.log" | tail -1
  grep -a "DAGGER_DEF" "runs/c3ev_${INST}.out.log" | tail -1
done
