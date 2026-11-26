#!/bin/bash
# Placement-mode x placement-gate matrix, one episode per arm.
#
# buildprobe6 (2026-10-22) settled one hypothesis by itself: mode 0 (the
# bridge's hand-filled Place event) and mode 1 (the engine's own Place ctor
# 0x4C6AE0) both ended the episode at `bld=5`, money untouched at 13900-14400,
# so the Frame/HouseIndex rounding we hand-computed was not the fault.  That
# run's PLACE_WATCH lines were unreadable -- the repo logs through fmt
# (`{}`), and the first build passed printf `%d` placeholders, which fmt
# silently drops.  The build under test here is md5
# 406943897aba300b8f0ad354eca653e3: fmt formatting, one line per event instead
# of one per frame, `mode=` so the env-var propagation is visible, and
# `iknow=`, the engine's own placement safety gate at 0xA8E7AC
# (Unsorted::IKnowWhatImDoing, raised by the AI base builder, left 0 in a
# spawner match), which RA2YRCPP_IKNOW=1 now raises for exactly as long as a
# placement event is in flight.
#
# 2x2 so the answer is a single bit per arm, all four on the ring channel
# (--shm-place 1, game thread) and on the same map:
#   env1  mode=1 iknow=0   readable repeat of probe6's arm
#   env2  mode=1 iknow=1
#   env3  mode=2 iknow=0   SpecialPlace keyed on the limbo object's UniqueID
#   env4  mode=2 iknow=1
# Verdicts:
#   29. `mode=` must name the arm that was asked for -- if it reads 0 the env
#       var never reached gamemd and every conclusion below is void.
#   30. An arm that moves `bld` 5->6 and drops the bank by the item's cost is
#       the native build entry; it goes into the teacher and into stage C.
#   31. If every arm leaves bld=5, `exec=`/`in_outlist=` say which side dies:
#       exec=1 with in_outlist=0 means the engine consumed the event and
#       ignored it (payload/handler dead end), while the record still sitting
#       in the OutList with a queue that never shrinks means the spawner never
#       runs the event executor -- in both cases base growth is not reachable
#       through the queue, criteria 17/20/23/26 stand, and stage C starts
#       without a working BUILD action.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

run_worker() {
  local INST=$1 MODE=$2 IKNOW=$3
  local LOG=runs/buildprobe7_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe7 ${INST} mode=${MODE} iknow=${IKNOW} =====" >> "$LOG"
  RA2YRCPP_PLACE_MODE="$MODE" RA2YRCPP_IKNOW="$IKNOW" RA2_PLACE_DEBUG=1 \
    "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map dry_heat --steps 260 --press-every 12 \
    --building "Service Depot" --shm-place 1 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe7 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 1 0 &
run_worker env2 1 1 &
run_worker env3 2 0 &
run_worker env4 2 1 &
wait
echo "===== BUILDPROBE7 DONE ====="
