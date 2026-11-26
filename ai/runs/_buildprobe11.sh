#!/bin/bash
# Does the *shipping* place path grow the base?  One arm per building size.
#
# buildprobe10 (read 2026-10-22 08:36) is the batch that answered the question
# buildprobe6/7/8/9 could not, on one arm of two.  env126 pressed the queried
# cells through the gRPC channel and the depot went onto the map:
#   step=11  cell=(11136,20096) dist=1810 code=0  bld=5
#   step=36  cell=(11392,20096) dist=1863 code=0  bld=5
#   step=61  cell=(11648,20096) dist=1949 code=0  bld=5
#   step=86  cell=(11136,20352) dist=1557 code=0  bld=5
#   step=111 cell=(11392,20352) dist=1619 code=0  bld=5
#   step=117 PROBE_VERDICT new_building_on_map=yes fs_bld=6
#   PROBE_END bld=6 limbo=[] bld_names=[Barracks, Construction Yard, Ore Refinery,
#               Power Plant, Service Depot, War Factory]
# i.e. five accepted presses, the fifth one took, and both state views (SHM
# `bld` and gRPC `grpc_bld`) were still 5 at step=110 and 6 at step=117 -- so
# this is not the frozen-cache artefact of task #57.  The bank story in
# criteria 37/40 was itself wrong: the 800 was already charged at PRODUCE time
# (money 14200 -> 13700 across the produce), so placement never moves it.
# What is still open is whether the *code the teacher and PPO actually run*
# (env/actions.py:place_pending, driven from _build_native_probe.py:293-299 with
# --shm-place 0, and every env step inside ra2_env) reproduces that, because
# place_pending presses its cells farthest-first while the cell that landed here
# sat at dist=1619 of 51 candidates.
#
# env127's arm is void: it never opened (`PLACE_DBG placed=0 rows=0`,
# `PROBE_OPENING_TIMEOUT wall=424.7s`) and env126's first queries threw
# `RuntimeError: <Queue ...> is bound to a different event loop` until step 11
# -- a probe defect, recorded, not a game answer.
#
# Two idle instances, shipping path, build md5 406943897aba300b8f0ad354eca653e3:
#   env126  --building "Service Depot"   the 2x2-ish structure the probes use
#   env127  --building "Power Plant"     a one-cell type: if foundation size is
#                                        what the engine's own placement check
#                                        dislikes, this is the arm that shows it
# Verdicts:
#   48. At least one arm reaching `PROBE_VERDICT ... new_building_on_map=yes`
#       with fs_bld > the opening 5 means the shipping path grows the base.
#       BUILD then belongs in the teacher (task #48: Service Depot insurance and
#       a replacement War Factory) and stage C inherits it.
#   49. `PLACE_DBG placed=1` with bld frozen at 5 is fix5 again -- acceptance is
#       not landing -- and only criterion 48's `new_building_on_map` counts.
#       Neither arm showing it closes base growth through the shipping path and
#       stage C runs without BUILD, as criteria 35/38/41 already allow.
#   50. Whichever arm lands, the `cell=... dist=` line at the step before the
#       verdict is the cell to lead with: if the 1-cell Power Plant lands at a
#       much larger distance than the depot did, distance is not the variable
#       and the farthest-first order in place_pending can stay; if only the
#       small type lands, proximity is foundation-size dependent and
#       place_pending's ordering has to change.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3

echo "===== probe11 preflight $(date) ====="
tasklist | grep -ci gamemd-spawn | tr -d '\r' | xargs -I{} echo "residual gamemd-spawn procs: {}"
for i in env126 env127; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done

run_worker() {
  local INST=$1 BLD=$2
  local LOG=runs/buildprobe11_${INST}.out.log
  : > "$LOG"
  echo "===== buildprobe11 ${INST} building=${BLD} shipping-path =====" >> "$LOG"
  RA2_PLACE_DEBUG=1 "$PY" -u env/_build_native_probe.py \
    --instance "$INST" --map dry_heat --steps 300 --press-every 12 \
    --building "$BLD" --shm-place 0 --frame-skip 10 >> "$LOG" 2>&1
  echo "===== buildprobe11 ${INST} DONE =====" >> "$LOG"
}

run_worker env126 "Service Depot" &
run_worker env127 "Power Plant" &
wait
echo "===== BUILDPROBE11 DONE $(date) ====="
