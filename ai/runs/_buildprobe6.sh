#!/bin/bash
# Native placement entry: three bridge-side placement modes, one episode each.
#
# buildprobe4/5 (2026-10-22) established that the whole BUILD chain upstream of
# the engine's Place handler is good -- produce queues, the structure really
# reaches limbo (ring code 90, not 25), the state pump is alive, and
# place_building returns result_code=0 7-8 times per episode -- yet `bld=` never
# left 5 and not one credit left the bank.  `result_code=0` only proves
# EventClass::AddEvent wrote the record, so this round asks the DLL itself.
#
# The build under test is md5 1eb9aaf06f5c1c6c63dc6c9ac923ed53 (previous
# canonical kept at instances/libra2yrcpp.dll.bak_c6431a9).  It adds
# RA2YRCPP_PLACE_MODE, read by StateContext::place_building:
#   0  the bridge's hand-filled NETWORK_EVENT_Place (what every batch ran)
#   1  the engine's own Place ctor 0x4C6AE0 (Westwood sets Frame/HouseIndex)
#   2  the engine's SpecialPlace ctor 0x4C6B60, keyed on the limbo object's
#      UniqueID instead of on the type class
# and PLACE_WATCH, logged on the game thread a few frames after each push:
# `mode/f+/type/exec/house/in_outlist/bld=a->b/out=Count/Head/Tail/
# do=Count/Head/Tail`.  All three arms drive the lock-free ring (--shm-place 1)
# so the call runs on the game thread and only onto cells the engine's own
# PlaceQuery approved (1 cell = 256 coordinate units).
#
# Verdicts, read per arm:
#   A. which mode moves bld (and the python-side DAGGER_PROD / PROBE_SHMPLACE
#      money line with it) -- that is the native build entry and goes to the
#      teacher; a mode that leaves in_outlist=0 with exec=1 was consumed by the
#      engine and ignored, which is a payload answer, not a plumbing one.
#   B. if no mode grows the base, base growth is not reachable through the event
#      queue at all, and per criteria 17/20/23 the teacher rule rounds stop:
#      stage C (PPO on runs/commander_bc2.pt) takes over.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

run_worker() {
  local INST=$1 MODE=$2 MAP=$3
  local LOG=runs/buildprobe6_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe6 ${INST} mode=${MODE} ${MAP} =====" >> "$LOG"
  RA2YRCPP_PLACE_MODE="$MODE" RA2_PLACE_DEBUG=1 "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map "$MAP" --steps 260 --press-every 12 \
    --building "Service Depot" --shm-place 1 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe6 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 0 dry_heat &
run_worker env3 1 dry_heat &
run_worker env4 2 arctic_circle &
wait
echo "===== BUILDPROBE6 DONE ====="
