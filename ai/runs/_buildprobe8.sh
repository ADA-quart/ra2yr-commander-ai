#!/bin/bash
# Ring-channel placement matrix, second attempt, with the limbo object read
# from the representation that actually carries it.
#
# Why buildprobe7 was void (read 2026-10-22 08:09): all four arms pressed the
# ring button through ``limbo_building()``, which walks the shared-memory
# factory rows and their objects.  env1's episode shows that table is blind for
# the whole match -- ``PROBE_STATE ... limbo=[] own_limbo=[]`` and 13x
# ``PROBE_SHM step=N skip limbo_obj=False`` -- while the gRPC state of the same
# frame carries the finished depot (``PROBE_GRPC ... own_limbo=[(289207344,
# 'Allied Service Depot', 0, 6)]``, in_limbo=1 on_map=0).  So not one Place
# event was ever queued from the ring, no ``PROBE_SHMPLACE`` line exists, and
# the mode arms were never exercised.  The probe now falls back to the gRPC
# object pointer (the ring only needs the pointer; the DLL resolves it) and,
# because there is no shared-memory object to hand ``get_place_locations``,
# walks a fixed ring of cells around the yard and lets the DLL's own
# proximity/CanPlaceHere guards refuse the bad ones with code 90.
#
# Two more facts from that readout, both load-bearing for stage C:
#   * ``attempts={}`` at every sample is consistent with the executor's own
#     ``place_pending`` popping the counter on ``result_code==0`` -- the gRPC
#     channel does reach the handler, and the building still never appears.
#   * ``instances/envN/ra2yrcpp.log`` stops being written at the map load
#     (4126 bytes, mtime 08:00, while the match ran to 08:05), so the
#     ``PLACE_WATCH`` lines cannot be read this round either.  ``mode=`` stays
#     unverified; the verdict here rests on ``bld=``/``money=``/ring codes.
#
# Arms, all on the ring (--shm-place 1), same map, build md5
# 406943897aba300b8f0ad354eca653e3:
#   env1  mode=0 iknow=0   control: the bridge's hand-built Place protobuf, now
#                          genuinely queued on the game thread
#   env2  mode=1 iknow=1   engine's own Place ctor 0x4C6AE0 + safety gate raised
#   env3  mode=1 iknow=0   engine's own Place ctor only
#   env4  mode=2 iknow=1   SpecialPlace ctor 0x4C6B60 keyed on UniqueID + gate
# Verdicts:
#   32. Each arm must show ``PROBE_SHMPLACE ... code=`` rows at all.  Zero rows
#       means the gRPC fallback still cannot name the object and the batch is
#       void a second time -- do not conclude anything about placement from it.
#   33. code=90 on every cell means the fixed ring never contains an
#       engine-approved cell; that is a probe-geometry answer, not a game answer,
#       and the spot list has to come from get_place_locations instead.
#   34. An arm that moves ``bld`` 5->6 and drops the bank by the item's cost
#       (Service Depot, Cost=800 in ai/data/rulesmd.ini) is the native build
#       entry: it goes into the teacher and into stage C.
#   35. If every arm ends at bld=5, base growth is not reachable through the
#       event queue, criteria 17/20/23/26/31 stand, and stage C
#       (env/train_commander_ppo_v2.py --init runs/commander_bc2.pt) starts
#       without a working BUILD action.  The MCV route is not an alternative:
#       ai/data/rulesmd.ini:6973 gives AMCV ``Prerequisite=GAWEAP,GADEPT`` and
#       ``TechLevel=10`` while the opening base has no Service Depot, and
#       ``DeploysInto=GACNST`` only rebuilds the yard, not the War Factory.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe

echo "===== preflight $(date +%H:%M:%S) ====="
tasklist //FI "IMAGENAME eq gamemd-spawn-ra2yrcpp.exe" | grep -c gamemd-spawn || true
md5sum instances/env{1,2,3,4}/libra2yrcpp.dll

run_worker() {
  local INST=$1 MODE=$2 IKNOW=$3
  local LOG=runs/buildprobe8_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe8 ${INST} mode=${MODE} iknow=${IKNOW} =====" >> "$LOG"
  RA2YRCPP_PLACE_MODE="$MODE" RA2YRCPP_IKNOW="$IKNOW" RA2_PLACE_DEBUG=1 \
    "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map dry_heat --steps 260 --press-every 12 \
    --building "Service Depot" --shm-place 1 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe8 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 0 0 &
run_worker env2 1 1 &
run_worker env3 1 0 &
run_worker env4 2 1 &
wait
echo "===== BUILDPROBE8 DONE $(date +%H:%M:%S) ====="
