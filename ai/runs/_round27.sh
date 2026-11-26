#!/usr/bin/env bash
# round27-A (#319-322): AA doctrine -- one Patriot, the rest on IFVs/Guardian GIs.
#
# 26-C env2 asked for four Patriots (AA_TARGET_AIR=4) at -50 power each: pwr
# dipped to 15 at step 700 and -60 at 1150 before the plants caught up.  rulesmd
# [NASAM] is 1000 credits / -50 power / air-only; the mobile layer is free power
# ([FV] HoverMissile 25x2 r6, Guardian GI [MissileLauncher] 40 r8).  The Allied
# side has no nuclear reactor (+2000) -- that is Soviet [NANRCT] -- so the bank
# for static AA is the grid, not the wallet.
#
# A: new doctrine (1 Patriot cap, 6 mobile, power floor +100) on env2/env3.
# B: control (4 Patriots, 4 mobile, gate off) on env5, same map as env2.
# Everything else identical to r26c (prism geo/target, deploy posture).
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
RUN=${RUN:-r27a}
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
ARMS="env2:dry_heat:1:6:100 env3:arctic_circle:1:6:100 env5:dry_heat:4:4:-10000"
cd "$AI" || exit 1

say() { echo "===== R27A $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("R27_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 PAT=$3 MOB=$4 FLOOR=$5
  local LOG=runs/${RUN}_${INST}.out.log
  : > "$LOG"
  echo "===== R27 ${INST} ${MAP} patriot_cap=${PAT} mobile=${MOB} floor=${FLOOR} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR="$PAT" RA2_AA_MOBILE_TARGET="$MOB" \
  RA2_AA_POWER_FLOOR="$FLOOR" \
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
  echo "===== R27 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP PAT MOB FLOOR <<< "$A"
  run_worker "$INST" "$MAP" "$PAT" "$MOB" "$FLOOR" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
done
"$PY" runs/_def25_read.py "$RUN" | tee "runs/${RUN}_summary.txt"
