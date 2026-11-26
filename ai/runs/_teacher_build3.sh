#!/bin/bash
# Does BUILD work once the place command is run on the loop that owns the client?
#
# teacher_build2 (2026-10-22, 08:47) was void, and it is what found the bug.  Its
# env126 arm froze at step ~744 and its env127 arm at ~step 800: both stopped
# reporting any state change (money 2507 / 4901 flat across steps 850-900, four
# identical DAGGER_DEF rows in a row) and neither printed DAGGER_OUTCOME, because
# the game process was simply gone.  Two defects were visible in the logs:
#
#   1. `place_pending` was awaited in the *harness* loop although `M` belongs to
#      RA2Env._loop (env/ra2_env.py:287).  With the new label the second episode
#      said exactly what that costs:
#      `PLACE_DBG placed=0 own=1/all=2 o=0x113d01f0:t=0xd8be6f0:m=-1:
#        query_RuntimeError:<Queue at ... maxsize=0 tasks=247> is bound to a
#        different event loop`
#      i.e. a real finished building WAS waiting to be placed, and every query
#      for it died in the client, leaving 247 abandoned tasks on the env loop --
#      the same half-open-connection leak env/ra2_env.py:_rebuild_connection was
#      written to clean up.  env126 showed the other face of the same crossing:
#      `DAGGER_PLACE_ERR step=744..900 TimeoutError` on every twelfth decision.
#      Now routed through `env.await_on_loop`.
#   2. Nothing noticed the engine stopping, so a dead instance kept "playing" and
#      would have written an episode of frozen state into the expert data.  The
#      loop now breaks on 25 decisions with an unmoved frame and prints
#      `DAGGER_DEAD_INSTANCE`.
#
# The label also settled an old argument: the shared-memory object table reports
# `limbo=0` while the gRPC state carries the finished building, so SHM is blind
# here (task #61) and a `spots=0` line without an `err=` was never evidence that
# the engine refused the cell.
#
# 2 instances x 2 episodes, 6000 decisions each, one easy (AIDifficulty=0)
# computer, build md5 406943897aba300b8f0ad354eca653e3, same maps and flags as
# build2 so the numbers stay comparable:
#   env126 dry_heat      env127 arctic_circle
#
# Verdicts:
#   56. No `query_RuntimeError`, no `is bound to a different event loop` and no
#       `DAGGER_PLACE_ERR ... TimeoutError` in any episode.  If they persist the
#       loop crossing was not the cause and BUILD has to go through the SHM ring.
#   57. Every `PLACE_DBG ... own>=1` must be followed within ~50 decisions by
#       either `DAGGER_PLACED` plus `DAGGER_DEF bld=` above this episode's opening
#       count, or a refusal that carries the engine's own `err=` text.  Silent
#       `spots=0` forever is the phantom and is not an answer.
#   58. Stability: no `DAGGER_DEAD_INSTANCE` before decision 2000.  If it appears
#       anyway the instance death is real and independent of this session's
#       process kills, and goal item (4) (3 h continuous) needs its own fix first.
#   59. Rescue: when the War Factory is lost, a later `build-role` press must name
#       it and put it back on the map, and survival must beat the 1750~2200
#       decision band the long6k teacher matches died in.
#   60. Iron rule unchanged (no executed harvester order), and at least one
#       `verdict=win`.  If the base grows and every episode still loses, BUILD was
#       a capability gap and not the loss cause, and stage C is the route.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=build3
EPS=2
STEPS=6000

echo "===== teacher_${TAG} preflight $(date) ====="
for i in env126 env127; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py || exit 1
echo "compile=OK"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    echo "===== ${TAG} ${INST} ep=${EP} exit=$? =====" >> "$LOG"
  done
}

run_worker env126 dry_heat &
run_worker env127 arctic_circle &
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
