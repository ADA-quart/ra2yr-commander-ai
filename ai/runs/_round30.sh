#!/usr/bin/env bash
# round30 (#339-344): hold the strike target so a march can finish.
#
# r29a read (2026-10-24), with the defence-reach pocket already in place:
#   * buildings DID enter the authorised set (tgt=soviet_shipyard / tesla_coil),
#     but no ATTACK ever landed on one: enemy_bld_hp flat 26250 / 25250 /
#     27400 in all three arms, and zero `attack-building-cell` orders.
#   * the corpus says why: 134 attack samples over 34 distinct targets, median
#     run of two samples (16 decisions) on any one, while the marches started
#     32-41 cells out.  Every re-ranking re-tasked the army to the nearest new
#     contact before it arrived.
#
# Treatment (env2/env3): the strike lock (STRIKE_HOLD_FRAMES=900, the push
# latch's own span).  Control (env5): lock disabled, everything else equal.
#
# Pre-registered (set before the run):
#   C1 any lock arm: a DAGGER_ATK sample with bld=1 is seen twice on the same
#      slot/cell and its hp falls, OR enemy_bld_hp drops >= 200 from its peak.
#   C2 the lock arms' median target run beats r29a's 2.0 samples (from the npz
#      labels), i.e. the army stays on one target long enough to close.
#   C3 attribution only: verdict/end/peak_army of each arm vs the control.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
RUN=${RUN:-r30a}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
# INST:MAP:STRIKE_HOLD_FRAMES
ARMS="env2:dry_heat:900 env3:arctic_circle:900 env5:dry_heat:0"
cd "$AI" || exit 1

say() { echo "===== R30A $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R30_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 HOLD=$3
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== R30 ${INST} ${MAP} strike_hold=${HOLD} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 \
  RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.0 RA2_POCKET_LEGACY=0 \
  RA2_STRIKE_HOLD_FRAMES="$HOLD" \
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
  echo "===== R30 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP HOLD <<< "$A"
  run_worker "$INST" "$MAP" "$HOLD" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_r29_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
