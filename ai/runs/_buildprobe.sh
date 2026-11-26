#!/bin/bash
# Build-chain probe: three instances, three different buildings, one episode each.
#
# Verdict bit per instance: does a pressed building ever become a factory row, a
# limbo object, or a new own building (PROBE_VERDICT / PROBE_PLACED)?
# dagger_mob1 (2026-10-22) pressed build-role 8 times in 1100 decisions and the
# owned-building list only shrank, so the question is which link of
# produce-order -> limbo -> placement is dead.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

run_worker() {
  local INST=$1 BLD=$2 MAP=$3
  local LOG=runs/buildprobe_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe ${INST} ${BLD} ${MAP} =====" >> "$LOG"
  "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map "$MAP" --steps 250 --press-every 10 \
    --building "$BLD" --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe ${INST} DONE =====" >> "$LOG"
}

run_worker env1 "Service Depot" dry_heat &
run_worker env2 "Power Plant" dry_heat &
run_worker env3 "Barracks" dry_heat &
wait
echo "===== BUILDPROBE DONE ====="
