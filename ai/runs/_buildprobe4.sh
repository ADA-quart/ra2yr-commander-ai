#!/bin/bash
# Placement-cell probe, three arms, one episode each.
#
# probe_shm1 (2026-10-22) pushed the ring at offsets of 6 and 5 coordinate units
# and got code 90 = "Proximity/CanPlaceHere failed" 127 times in a row.  One cell
# is 256 units (pyra2yr test_util.py:189 multiplies the query grid by 256), so
# every try was inside the Construction Yard's own footprint.  This round asks
# the engine which cells it accepts and places on those, through all three
# channels, so one episode names the dead link:
#   env1  0  the real training path (executor.place_pending)
#   env3  1  shared-memory ring, FASTCMD_OP_PLACE_BUILDING
#   env4  2  one direct gRPC PlaceBuilding per approved cell
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

run_worker() {
  local INST=$1 MODE=$2 BLD=$3 MAP=$4
  local LOG=runs/buildprobe4_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe4 ${INST} mode=${MODE} ${BLD} ${MAP} =====" >> "$LOG"
  RA2_PLACE_DEBUG=1 "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map "$MAP" --steps 220 --press-every 15 \
    --building "$BLD" --shm-place "$MODE" --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe4 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 0 "Service Depot" dry_heat &
run_worker env3 1 "Service Depot" dry_heat &
run_worker env4 2 "Service Depot" dry_heat &
wait
echo "===== BUILDPROBE4 DONE ====="
