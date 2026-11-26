#!/usr/bin/env bash
# econ1 (#242-247): income scale A/B on the rule teacher.
#
# S3 (_scale_probe.sh, 18:30) already ruled out the factory side: with four War
# Factories legal the army peaked at 33 like the baseline and the bank was spent
# to 8 credits, so the limit is income, not production slots.  This batch moves
# only the income side: RA2_MINER_CAP 4 (control) vs 10, with the refinery
# standing target derived from the cap (one dock per two harvesters).
# Defaults are unchanged, so the two control arms are the current teacher.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:4 env2:dry_heat:4 env3:arctic_circle:10 env5:dry_heat:10"
STEPS=${STEPS:-6000}
cd "$AI" || exit 1

say() { echo "===== ECON $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("ECON_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 CAP=$3
  local LOG=runs/econ_${INST}.out.log
  : > "$LOG"
  echo "===== ECON ${INST} ${MAP} steps=${STEPS} miner_cap=${CAP} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/econ_${INST}.npz" >> "$LOG" 2>&1
  echo "===== ECON ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP CAP <<< "$A"
  run_worker "$INST" "$MAP" "$CAP" &
done
wait
say "DONE"
for A in $ARMS; do
  INST=${A%%:*}
  echo "--- $INST cap=$(cut -d: -f3 <<< "$A")"
  grep -a "DAGGER_TERMINAL" "runs/econ_${INST}.out.log" | tail -1
  grep -a "DAGGER_DEF" "runs/econ_${INST}.out.log" | tail -1
done
