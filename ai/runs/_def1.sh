#!/usr/bin/env bash
# def1 (#248-253): static-defense A/B on top of the validated economy recipe.
#
# econ1 raised the miner cap and bought 2.7x survival on dry_heat, but the scaled
# arm still died the same way: bld 17 -> 7 between step 1500 and 1800 while the
# enemy went 71 -> 83 units, and the enemy composition at the end was infantry
# (conscript 34 / flak 6 / rhino 5).  Pill Boxes are the cheap counter to that
# wave, so this batch doubles only DEFENSE_TARGET (4 -> 8) on top of
# RA2_MINER_CAP=10, which both arms share.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:4 env2:dry_heat:4 env3:arctic_circle:8 env5:dry_heat:8"
STEPS=${STEPS:-6000}
CAP=${CAP:-10}
cd "$AI" || exit 1

say() { echo "===== DEF $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("DEF_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 DEF=$3
  local LOG=runs/def_${INST}.out.log
  : > "$LOG"
  echo "===== DEF ${INST} ${MAP} steps=${STEPS} miner_cap=${CAP} def_target=${DEF} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_DEFENSE_TARGET="$DEF" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/def_${INST}.npz" >> "$LOG" 2>&1
  echo "===== DEF ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP DEF <<< "$A"
  run_worker "$INST" "$MAP" "$DEF" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP DEF <<< "$A"
  echo "--- $INST ${MAP} def=${DEF}"
  grep -a "DAGGER_TERMINAL" "runs/def_${INST}.out.log" | tail -1
  grep -a "DAGGER_DEF" "runs/def_${INST}.out.log" | tail -1
done
