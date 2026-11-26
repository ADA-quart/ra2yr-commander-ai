#!/usr/bin/env bash
# ref1 (#260-265): does the refinery-first expansion order starve the factory role?
#
# fac1 telemetry settled it: `DAGGER_PROD ... bld=[...]` carried one War Factory
# at steps 1000/1200/1400 in all four arms, target 2 or 4 alike, because
# SCALE_ROLES runs power -> refinery -> factory and the refinery target (five at
# RA2_MINER_CAP=10) never finished.  This batch keeps miner cap 10 and factory
# target 4 in every arm and moves only RA2_REF_FOLLOWS_MINERS: the refinery
# target becomes max(2, min(5, ceil(standing_miners / 2))).
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:0 env2:dry_heat:0 env3:arctic_circle:1 env5:dry_heat:1"
STEPS=${STEPS:-6000}
CAP=${CAP:-10}
FAC=${FAC:-4}
cd "$AI" || exit 1

say() { echo "===== REF $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("REF_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS miner_cap=$CAP factory_target=$FAC arms=4"

run_worker() {
  local INST=$1 MAP=$2 DYN=$3
  local LOG=runs/ref_${INST}.out.log
  : > "$LOG"
  echo "===== REF ${INST} ${MAP} steps=${STEPS} miner_cap=${CAP} factory_target=${FAC} ref_follows_miners=${DYN} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS="$DYN" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/ref_${INST}.npz" >> "$LOG" 2>&1
  echo "===== REF ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP DYN <<< "$A"
  run_worker "$INST" "$MAP" "$DYN" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP DYN <<< "$A"
  echo "--- $INST ${MAP} ref_follows_miners=${DYN}"
  grep -a "DAGGER_TERMINAL" "runs/ref_${INST}.out.log" | tail -1
  L=$(grep -a "DAGGER_PROD step=1200 " "runs/ref_${INST}.out.log" | head -1)
  echo "step1200 wf=$(echo "$L" | grep -o 'War Factory' | wc -l) ref=$(echo "$L" | grep -o 'Ore Refinery' | wc -l) $(echo "$L" | grep -o 'fac=[0-9]* busy=[0-9]* queued=[0-9]*')"
done
