#!/usr/bin/env bash
# round25 (#303-309): table-driven defenses.
#
# The teacher used to know anti-air only as the name "patriot", treat every
# gun's reach as the constant 16 cells, and buy the cheapest legal emplacement.
# rulesmd answers all three: AA lives on the projectile, GuardRange is absent so
# the weapon Range is the reach, and every defense carries Anti{Infantry,Armor,
# Air}Value.  env1/env2 run the table path (RA2_DEF_TABLE=1); env3/env5 are the
# pre-25 counterfactual (RA2_DEF_TABLE=0: name-only AA, flat 16, cheapest).
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:1 env3:arctic_circle:0 env2:dry_heat:1 env5:dry_heat:0"
STEPS=${STEPS:-4000}
RUN=${RUN:-def25}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== DEF25 $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("DEF25_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 TABLE=$3
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== DEF25 ${INST} ${MAP} steps=${STEPS} table=${TABLE} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=4 RA2_AA_MOBILE_TARGET=4 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE="$TABLE" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1
  echo "===== DEF25 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP TABLE <<< "$A"
  run_worker "$INST" "$MAP" "$TABLE" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP TABLE <<< "$A"
  echo "--- $INST ${MAP} table=${TABLE}"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_def25_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
