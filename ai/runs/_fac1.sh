#!/usr/bin/env bash
# fac1 (#254-259): production-capacity A/B on top of the validated economy recipe.
#
# def1 ruled the static-defense lever out (arctic +5%, dry_heat -26%, both inside
# the 2.3x run-to-run spread of identical configs).  What the arctic def=4 arm
# shows instead: mobile 42 at step 1500 with 20610 credits in the bank, mobile 47
# at 1800 with 23260, i.e. production is slower than income and the bank grows
# ~5 credits per decision.  Two War Factories build ~1 unit per 60 decisions;
# four would double the queue.  This batch moves only RA2_FACTORY_TARGET (2 -> 4)
# with RA2_MINER_CAP=10 shared by every arm.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:2 env2:dry_heat:2 env3:arctic_circle:4 env5:dry_heat:4"
STEPS=${STEPS:-6000}
CAP=${CAP:-10}
cd "$AI" || exit 1

say() { echo "===== FAC $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("FAC_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS miner_cap=$CAP arms=4"

run_worker() {
  local INST=$1 MAP=$2 FAC=$3
  local LOG=runs/fac_${INST}.out.log
  : > "$LOG"
  echo "===== FAC ${INST} ${MAP} steps=${STEPS} miner_cap=${CAP} factory_target=${FAC} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/fac_${INST}.npz" >> "$LOG" 2>&1
  echo "===== FAC ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP FAC <<< "$A"
  run_worker "$INST" "$MAP" "$FAC" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST fac=$(cut -d: -f3 <<< "$A")"
  grep -a "DAGGER_TERMINAL" "runs/fac_${INST}.out.log" | tail -1
  grep -a "DAGGER_DEF" "runs/fac_${INST}.out.log" | tail -1
done
