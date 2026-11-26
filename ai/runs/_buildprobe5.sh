#!/bin/bash
# Event-queue probe: does a Place event the bridge reports as accepted ever get
# executed by the game?
#
# buildprobe4 (2026-10-22) narrowed the BUILD chain to one link.  Everything
# upstream of it is now known good: the produce order queues (factory row
# p54:f2), the engine really delivers the structure into limbo (the ring answered
# code 90 = Proximity/CanPlaceHere, not 25 = "not in limbo"), the state pump is
# alive (frame advances, restarts=0), and place_pending gets result_code=0 seven
# times per episode.  Yet bld= never left 5 and not one credit left the bank.
# result_code=0 only means ``EventClass::AddEvent`` put the record in the
# OutList, so the remaining question is which side of the queue it dies on --
# ``is_executed`` on the event rows answers it in one episode.
#   env1 / env3  the normal training path (place_pending), dry_heat
#   env4         the same, arctic_circle, as a second map
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/buildprobe5_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe5 ${INST} ${MAP} =====" >> "$LOG"
  RA2_PLACE_DEBUG=1 "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map "$MAP" --steps 140 --press-every 15 \
    --building "Service Depot" --shm-place 0 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe5 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 dry_heat &
run_worker env3 dry_heat &
run_worker env4 arctic_circle &
wait
echo "===== BUILDPROBE5 DONE ====="
