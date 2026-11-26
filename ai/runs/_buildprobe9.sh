#!/bin/bash
# Ring placement on cells the engine itself approved -- the first arm-to-arm
# test that actually reaches the DLL handler.
#
# buildprobe8 (read 2026-10-22 08:14) is the first batch where the ring really
# fired: env3 (mode=1) logged 8x ``PROBE_SHMPLACE ... code=90`` against the
# finished depot at ptr=0x113d1038, bld stayed 5, money stayed 13900. code=90 is
# the bridge's own throw -- "Proximity check failed"/"CanPlaceHere check failed"
# -- so those eight orders never even reached the event queue: the cells were
# the probe's synthetic ring around the yard (radii 14/11/8 cells, dist=5068
# units), and the engine does not like synthetic offsets.  That is a
# probe-geometry answer, exactly criterion 33, not a game answer.
#
# The spot list now always comes from ``get_place_locations``, which only needs
# the object's ``pointer_technotypeclass`` and ``pointer_house``
# (pyra2yr/test_util.py:193), so the gRPC object the limbo fallback hands over
# works as well as the shared-memory row buildprobe7 could not find.
#
# Two idle instances, two arms, same map, build md5 406943897aba300b8f0ad354eca653e3:
#   env126  mode=1 iknow=0   the engine's own Place ctor 0x4C6AE0
#   env127  mode=2 iknow=1   SpecialPlace ctor 0x4C6B60 keyed on UniqueID, with
#                            Unsorted::IKnowWhatImDoing (0xA8E7AC) raised while an
#                            event is in flight
# Verdicts:
#   36. ``PROBE_SHM step=... spots=N`` must be N>0 and the ``code=`` tally must
#       contain something other than 90.  All-90 again means the query itself is
#       returning cells the handler dislikes, and the guard is the suspect
#       (place_building calls DisplayClass::Passes_Proximity_Check through the
#       hardcoded dummy this-pointer 0x87F7E8), not the queue.
#   37. code=0 with ``bld`` 5->6 and the bank down 800 (Allied Service Depot
#       Cost=800, ai/data/rulesmd.ini) is the native build entry: it goes into
#       the teacher's place path and into stage C.
#   38. code=0 with bld stuck at 5 on both arms closes the event route: the
#       engine accepts the record and does nothing with it, criteria
#       17/20/23/26/31/35 stand, and stage C runs without a working BUILD action
#       (env/train_commander_ppo_v2.py --init runs/commander_bc2.pt).
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

echo "===== preflight $(date +%H:%M:%S) ====="
tasklist //FI "IMAGENAME eq gamemd-spawn-ra2yrcpp.exe" | grep -c gamemd-spawn || true
md5sum instances/env126/libra2yrcpp.dll instances/env127/libra2yrcpp.dll

run_worker() {
  local INST=$1 MODE=$2 IKNOW=$3
  local LOG=runs/buildprobe9_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe9 ${INST} mode=${MODE} iknow=${IKNOW} =====" >> "$LOG"
  RA2YRCPP_PLACE_MODE="$MODE" RA2YRCPP_IKNOW="$IKNOW" RA2_PLACE_DEBUG=1 \
    "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map dry_heat --steps 260 --press-every 12 \
    --building "Service Depot" --shm-place 1 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe9 ${INST} DONE =====" >> "$LOG"
}

run_worker env126 1 0 &
run_worker env127 2 1 &
wait
echo "===== BUILDPROBE9 DONE $(date +%H:%M:%S) ====="
