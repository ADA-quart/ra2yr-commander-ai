#!/usr/bin/env bash
# Scale probe S3: same 4 arms / 6000 decisions / teacher rules as _prod_probe.sh,
# with one change in env/commander_teacher.py -- when the bank >= SCALE_BANK the
# scale rule may stand a third power plant and four War Factories instead of two.
# Read (pre-registered in docs/route-2026.md, 第六轮): does the idle bank become
# army (mobile peak +30% vs prod baseline), does a push field >= 60 units, does
# any arm outlive 3000. Not a corpus batch.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle env2:dry_heat env3:arctic_circle env5:dry_heat"
STEPS=${STEPS:-6000}
cd "$AI" || exit 1

say() { echo "===== SCALE $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("SCALE_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" || { say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS arms=4"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/scale_${INST}.out.log
  : > "$LOG"
  echo "===== SCALE ${INST} ${MAP} steps=${STEPS} scale_bank=5000 =====" >> "$LOG"
  RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/scale_${INST}.npz" >> "$LOG" 2>&1
  echo "===== SCALE ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST"
  grep -a "DAGGER_TERMINAL" "runs/scale_${INST}.out.log" | tail -1
  grep -a "DAGGER_DEF" "runs/scale_${INST}.out.log" | tail -1
done
