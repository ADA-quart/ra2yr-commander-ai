#!/usr/bin/env bash
# round26 (#314-318): Prism chaining + Prism budget + GI deploy posture.
#
# Three changes ride on the round-25 table:
#   1. `_defense_item` pivots from the cheap Pill Box to the Prism Cannon once
#      four plain ground guns stand (RA2_PRISM_TARGET=3 towers, then quiet).
#   2. Placement chains the tower inside `[PrismSupport] Range=8`
#      (RA2_PRISM_GEO, control arms run the pre-26 near/far argsort).
#   3. `RA2_DEPLOY_POSTURE=1` lets standing GIs dig in while a raider is inside
#      the 16-cell ring and no push is allowed; hold is capped at 200 decisions.
#
# WAVE=A runs the posture on all four instances, geometry A/B split by map.
# WAVE=B is the posture control on env1/env2 with the same geometry.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
WAVE=${WAVE:-A}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
if [ "$WAVE" = "A" ]; then
  ARMS="env1:arctic_circle:1:1 env3:arctic_circle:0:0 env2:dry_heat:1:1 env5:dry_heat:0:0"
  RUN=${RUN:-r26a}
else
  ARMS="env1:arctic_circle:1:0 env2:dry_heat:1:0"
  RUN=${RUN:-r26b}
fi
cd "$AI" || exit 1

say() { echo "===== R26$WAVE $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R26_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK wave=$WAVE steps=$STEPS miner_cap=$CAP fac=$FAC arms=$(echo $ARMS | wc -w)"

run_worker() {
  local INST=$1 MAP=$2 GEO=$3 POSTURE=$4
  local LOG=runs/${RUN}_${INST}.out.log
  local PT=3
  [ "$GEO" = "1" ] || PT=0
  : > "$LOG"
  echo "===== R26 ${INST} ${MAP} geo=${GEO} posture=${POSTURE} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=4 RA2_AA_MOBILE_TARGET=4 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE=1 \
  RA2_PRISM_GEO="$GEO" RA2_PRISM_TARGET="$PT" \
  RA2_DEPLOY_POSTURE="$POSTURE" RA2_DEPLOY_MAX_HOLD=200 \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1
  echo "===== R26 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP GEO POSTURE <<< "$A"
  run_worker "$INST" "$MAP" "$GEO" "$POSTURE" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_def25_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
