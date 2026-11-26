#!/usr/bin/env bash
# round32 (#352-355): withdraw-outmatched A/B.
#
# r31a env3 (2026-10-25): at step 2100 committed=1 atk_ok=0, army 37 at 38
# cells, enemy mobile value 17600 vs ours 12400 -> no attack legal, no recall
# due (nearest raider 11.3 cells from home, outside DEEP_THREAT_CELLS), so the
# army stood in the open and lost 14 units in the next 50 decisions.  The base
# then fell at 2448.
#
# Treatment (env3): RA2_WITHDRAW_OUTMATCHED=1 -> committed + value gate closed
# emits DEFEND at the base (reason withdraw-outmatched) instead of nothing.
# Control (env5): 0, i.e. the r31 recipe.  Both arms keep the r31
# reachability gate on (UNREACHABLE_SAMPLES=12) so this A/B isolates one knob.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
RUN=${RUN:-r32a}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
# INST:MAP:WITHDRAW
ARMS="env3:arctic_circle:1 env5:dry_heat:0"
cd "$AI" || exit 1

say() { echo "===== R32 $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R32_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 WD=$3
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== R32 ${INST} ${MAP} withdraw=${WD} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.0 RA2_STRIKE_HOLD_FRAMES=900 \
  RA2_UNREACHABLE_SAMPLES=12 RA2_POCKET_LEGACY=0 \
  RA2_WITHDRAW_OUTMATCHED="$WD" \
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
  echo "===== R32 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP WD <<< "$A"
  run_worker "$INST" "$MAP" "$WD" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_r31_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
