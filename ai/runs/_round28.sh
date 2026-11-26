#!/usr/bin/env bash
# round28-A (#327-332): bank -> army, table-driven AA, parity attack door.
#
# r27b read (2026-10-24):
#   * env3 held 38 units / 25.9K credits against a 19.9K mobile enemy (1.30x)
#     for 1500 decisions and pressed ATTACK 4 times in 2988 decisions while
#     enemy_bld_hp climbed 5.2K -> 31.5K: the global 1.5x door never opened.
#   * env5 finished with aamob=3 = two BlackHawk Transports + one IFV.
#   * env3 bank 11K -> 18.8K at fac=1 busy=1 queued=1 (one production row).
#
# Treatment (env2/env3): RA2_AA_FILTER=1 (AA damage floor 10, no air/naval in
# the mobile-AA picker), RA2_FACTORY_DYNAMIC=1 (target 2 -> 4 when bank >= 6K
# and the vehicle queue is busy), RA2_ATTACK_FLOOR=1.0 (global door at parity;
# the 1.5x edge stays in the per-target pocket test).
# Control (env5): all three off, i.e. the r27b recipe.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
RUN=${RUN:-r28a}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
# INST:MAP:AA_FILTER:FACTORY_DYNAMIC:ATTACK_FLOOR
ARMS="env2:dry_heat:1:1:1.0 env3:arctic_circle:1:1:1.0 env5:dry_heat:0:0:1.5"
cd "$AI" || exit 1

say() { echo "===== R28A $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R28_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 AAF=$3 FACDYN=$4 AFLOOR=$5
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== R28 ${INST} ${MAP} aa_filter=${AAF} factory_dynamic=${FACDYN} attack_floor=${AFLOOR} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 \
  RA2_AA_FILTER="$AAF" RA2_FACTORY_DYNAMIC="$FACDYN" \
  RA2_ATTACK_FLOOR="$AFLOOR" \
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
  echo "===== R28 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP AAF FACDYN AFLOOR <<< "$A"
  run_worker "$INST" "$MAP" "$AAF" "$FACDYN" "$AFLOOR" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_def25_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
