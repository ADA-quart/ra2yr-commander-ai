#!/bin/bash
# Ask the DLL handler for the refusal text: same engine-approved cells, gRPC
# channel instead of the ring.
#
# buildprobe8 (read 2026-10-22 08:20) is the batch that moved the question, not
# answered it.  The limbo fallback worked -- every arm found the finished depot
# on the gRPC state (`PROBE_SHM step=N ring source=grpc ptr=0x...`) and
# `get_place_locations` handed back `spots=24` cells the engine itself had
# approved -- and then *all eleven* presses on *all three* surviving arms came
# back `code=90`, `bld=5`, bank pinned at 13900:
#   env1 mode=0  codes={90: 11}      env2 mode=1 iknow=1  codes={90: 11}
#   env3 mode=1  codes={90: 11}      env4 mode=2          died at `rows=0`
# So criterion 33 (probe geometry) is cleared and criterion 36 (not-all-90) is
# not.  Reading `src/ra2/state_context.cpp:269-283` against
# `src/commands_yr.cpp:213-222`, the two channels run the *same* guard pair on
# the *same* arguments: `coord_to_cell` of the queried cell,
# `DisplayClass_Passes_Proximity_Check` with the dummy this-pointer 0x87F7E8,
# `BuildingTypeClass_CanPlaceHere` with `H.self()`, and both resolve the house
# through `StateContext::current_player()`.  Query says 24 yes, write says 90 on
# every one of them.  That is a contradiction, and the ring cannot resolve it
# because code 90 is all the ring replies carry: `commands_game.cpp:470-481`
# collapses every `std::exception` to the number 90 and throws the `what()`
# text away (only "illegal mission"/"invalid cell"/"no deploy flags" get their
# own codes).  `instances/envN/ra2yrcpp.log` stops flushing at map load, so the
# `PLACE_WATCH` line that *does* know the mode is unreadable too.
#
# The gRPC channel does not throw the text away -- `Response.error_message`
# carries `what()` verbatim, and the probe already prints it (`err=`).  So this
# batch presses the queried cells through `M.M.place_building` on two idle
# instances, build md5 406943897aba300b8f0ad354eca653e3:
#   env126  RA2YRCPP_PLACE_MODE=1  IKNOW=0   engine's Place ctor 0x4C6AE0
#   env127  RA2YRCPP_PLACE_MODE=2  IKNOW=1   SpecialPlace ctor 0x4C6B60 on UniqueID
# Verdicts:
#   39. The `err=` text names which guard fired ("Proximity check failed",
#       "CanPlaceHere check failed", "failed to add event", "SpecialPlace needs
#       the limbo object").  Anything but a guard name means the throw comes
#       from somewhere else entirely and the whole guard story was a red
#       herring.  No text at all (err= with code!=0) means the response is not
#       filling the field and the ring rebuild has to carry a reason tag.
#   40. code=0 with `bld` 5->6 and the bank down 800 (Allied Service Depot
#       Cost=800, ai/data/rulesmd.ini) is the native build entry: it goes into
#       env/actions.py:place_pending, into the teacher, and into stage C.
#   41. code=0 with bld stuck at 5 on both arms closes the event route per
#       criteria 17/20/23/26/31/35 -- the spawner never runs a placed event --
#       and stage C proceeds without a working BUILD action.  MCV is not an
#       alternative for the real loss: [AMCV] Prerequisite=GAWEAP,GADEPT (ai/data/
#       rulesmd.ini:6973) needs GADEPT, which needs BUILD, and
#       DeploysInto=GACNST (6977) re-rolls a Construction Yard, never a War
#       Factory.
#   42. `mode=` is unverifiable in this batch (no readable PLACE_WATCH), so a
#       landing must be re-confirmed with the ring build that echoes the mode.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3

echo "===== probe10 preflight $(date) ====="
tasklist | grep -ci gamemd-spawn | tr -d '\r' | xargs -I{} echo "residual gamemd-spawn procs: {}"
for i in env126 env127; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done

run_worker() {
  local INST=$1 MODE=$2 IKNOW=$3
  local LOG=runs/buildprobe10_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe10 ${INST} mode=${MODE} iknow=${IKNOW} grpc-channel =====" >> "$LOG"
  RA2YRCPP_PLACE_MODE="$MODE" RA2YRCPP_IKNOW="$IKNOW" RA2_PLACE_DEBUG=1 \
    "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map dry_heat --steps 260 --press-every 12 \
    --building "Service Depot" --shm-place 2 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe10 ${INST} DONE =====" >> "$LOG"
}

run_worker env126 1 0 &
run_worker env127 2 1 &
wait
echo "===== BUILDPROBE10 DONE $(date) ====="
