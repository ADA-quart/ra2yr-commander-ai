#!/usr/bin/env bash
# round29 (#333-338): pocket = what can shoot, not everything nearby.
#
# r28a read (2026-10-24):
#   * env2/3/5 lost at 1786/2351/2430 decisions.
#   * enemy_bld_hp monotonic in all three arms (env2 3250 -> 19000) and not one
#     ATTACK in ~6500 decisions landed on a building.
#   * the pocket summed every structure within STRUCTURE_CELLS, so a dense
#     Computer base priced as one blob and no building inside ever cleared
#     1.5x.  Building orders that did fire (3/6/0) marched to a waypoint tens
#     of cells out and were recalled by raiders.
#
# Treatment (env2/env3): RA2_POCKET_LEGACY=0 -- mobile within 14 cells plus only
# the base defences whose own weapon Range reaches the target cell.
# Control (env5): RA2_POCKET_LEGACY=1 -- the r28a pocket model, every other knob
# identical, so any difference belongs to the pocket alone.
#
# Pre-registered (set before the run):
#   A1 any arm: enemy_bld_hp drops >= 200 from its peak AND a DAGGER_ATK line
#      records an ord hitting a building (the ATK log prints the target slot
#      and its hp; a drop with no building order does not count).
#   A2 base conversion / terrain deploy: if a live AMCV ever leaves bld=0, bld
#      returns >= 1 within 600 decisions, or the corpus shows move-rescue-base
#      and no DEPLOY press on a blocked 3x3 square.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
RUN=${RUN:-r29a}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
# INST:MAP:LEGACY
ARMS="env2:dry_heat:0 env3:arctic_circle:0 env5:dry_heat:1"
cd "$AI" || exit 1

say() { echo "===== R29A $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R29_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS arms=$(echo $ARMS | wc -w)"

run_worker() {
  local INST=$1 MAP=$2 LEGACY=$3
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== R29 ${INST} ${MAP} pocket_legacy=${LEGACY} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 \
  RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.0 RA2_POCKET_LEGACY="$LEGACY" \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE=1 \
  RA2_PRISM_GEO=1 RA2_PRISM_TARGET=3 \
  RA2_DEPLOY_POSTURE=1 RA2_DEPLOY_MAX_HOLD=200 \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1
  echo "===== R29 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP LEGACY <<< "$A"
  run_worker "$INST" "$MAP" "$LEGACY" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_def25_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
