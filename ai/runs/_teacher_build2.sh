#!/bin/bash
# Does the place_pending cursor fix turn the teacher's existing BUILD rules into
# a base that actually grows?
#
# The teacher's rules were never the missing part.  choose_teacher_action
# (env/commander_teacher.py:658-703) already (a) rebuilds any of the four base
# roles that stopped standing -- `_missing_role_item`, roles power/-1, refinery/-6,
# barracks/-3, war factory/-2, comment "A role that is destroyed gets rebuilt",
# (b) buys the Allied Service Depot as MCV insurance (`_mcv_gap_item`, because
# [AMCV] Prerequisite=GAWEAP,GADEPT and GADEPT is only producible while the yard
# stands), and (c) buys and deploys a construction vehicle once the yard is gone.
# Every one of those routes ends in the same place: a finished structure in
# limbo that never reaches the map.  That is why long6k_fix2/spend1/spend2/bar1/
# fix4 all printed `verdict=loss own_bld=0` with the base frozen at its 5 opening
# buildings while the AI reached 21-36 (criterion 14).
#
# Two defects in env/actions.py:place_pending are now fixed, from measured
# evidence:
#   * the attempt cursor was cleared on any `result_code == 0`, but an accept is
#     not a landing -- buildprobe10 got five consecutive accepts and the depot
#     only appeared after the fifth -- so every episode re-pressed the same three
#     farthest cells and the finished building sat in limbo for the rest of the
#     match.  The cursor now advances by the presses actually made and is dropped
#     only when the object stops being in limbo.
#   * the candidate box was a fixed 15x15 around the Construction Yard, and on
#     buildprobe11 env126 that returned `spots=0` on all 300 decisions for a
#     Service Depot (same instance, same item, same map returned 51 cells in
#     buildprobe10).  The query now walks 15 -> 23 -> 31, which stays under
#     cfg::PLACE_QUERY_MAX_LENGTH = 1024 (constants.hpp:32), because the DLL
#     silently truncates a longer list.
#
# 2 instances x 2 episodes, 6000 decisions each, one easy (AIDifficulty=0)
# computer, build md5 406943897aba300b8f0ad354eca653e3.  Flags copied from
# runs/_long6k_fix2.sh so the numbers stay comparable with the four failed
# teacher batches:
#   env126 dry_heat      env127 arctic_circle
# Verdicts:
#   51. `DAGGER_DEF bld=` must pass the episode's opening count in at least one
#       of the four episodes, and the `PLACE_DBG` `:idx=` values inside one
#       episode must rotate.  Rotating idx with bld frozen means the cursor fix
#       works and the engine simply refuses those cells -- then the remaining
#       suspect is the farthest-first ordering, not the counter.
#   52. A structure must leave limbo within ~50 decisions of appearing
#       (`DAGGER_PROD limbo=` / `PLACE_DBG ... limbo=1` must not repeat for
#       hundreds of decisions the way buildprobe11 env126 did with spots=0).
#   53. Rescue: when the War Factory is lost mid-episode, a later `build-role`
#       press must name it and put it back on the map, and survival must beat
#       the 1750~2200-decision death band the same runs died in.
#   54. Iron rule unchanged: no executed harvester order in any episode (miners
#       may be bought, never commanded).
#   55. Outcome: at least one `verdict=win`.  If the base grows and every episode
#       still loses, BUILD was a capability gap and not the loss cause, and stage
#       C (runs/_ppo_c1.sh, already running) is the route -- report it rather than
#       writing a fifth teacher rule.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=build2
EPS=2
STEPS=6000

echo "===== teacher_${TAG} preflight $(date) ====="
tasklist | grep -ci gamemd-spawn | tr -d '\r' | xargs -I{} echo "residual gamemd-spawn procs: {}"
for i in env126 env127; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
  done
  echo "===== ${TAG} ${INST} DONE =====" >> "$LOG"
}

run_worker env126 dry_heat &
run_worker env127 arctic_circle &
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
