#!/bin/bash
# Does BUILD land now that place_pending presses every live limbo building again?
#
# teacher_build3 (2026-10-22, 09:09) was void for a reason of my own making.  Both
# arms printed 85/87 identical `PLACE_DBG placed=0 own=0/all=1` lines -- one real
# finished building sitting in limbo that I never pressed, because the previous
# edit filtered the scan with `int(o.pointer_house) == int(me.self)`.  `pointer_house`
# is not the value `me.self` carries (the probe that got this right compared against
# `base._own_house`), so the filter dropped every candidate.  Consequences measured:
#   * env126/127 both hit `DAGGER_OPENING_TIMEOUT steps=126 wall=603.3s` with
#     `opening: 'waiting for placement ...'` and restarted the episode -- i.e. the
#     filter did not merely break mid-game BUILD, it broke the *opening*, because
#     env/ra2_env.py:745 calls this same function every 12 decisions.
#   * the games themselves were alive the whole time (`Get-Process
#     gamemd-spawn-ra2yrcpp` = 4, instances/envN/poc_result.txt still growing), so
#     "no placement" was never an engine verdict.
# The scan is now admit-anything-except-provably-enemy (`pointer_house` may only
# exclude, never select -- the same log also had `own=1/all=2`, so the field does
# match sometimes and dropping it entirely would have handed the computer free
# placements), and the harness still routes the coroutine through
# `env.await_on_loop`, which is what build2's
# `tasks=247 ... bound to a different event loop` proved necessary.
#
# 2 instances x 2 episodes, 6000 decisions each, one easy (AIDifficulty=0) computer,
# build md5 406943897aba300b8f0ad354eca653e3, same maps and flags as build2/3:
#   env126 dry_heat      env127 arctic_circle
#
# Verdicts:
#   61. The opening must complete: no `DAGGER_OPENING_TIMEOUT` in any episode.  If
#       it recurs, `place_pending` is still not landing the scenario's own pending
#       structures and every later BUILD judgement is moot.
#   62. No `query_RuntimeError`, no `is bound to a different event loop`, no
#       `DAGGER_PLACE_ERR ... TimeoutError`.  If they persist the loop crossing was
#       not the cause and BUILD has to go through the SHM ring.
#   63. Every `PLACE_DBG` line with `all>=1` must be followed within ~50 decisions
#       by `placed>=1` plus `DAGGER_DEF bld=` above this episode's opening count, or
#       by a refusal carrying the engine's own `err=` text.  `placed=0 all=1`
#       repeating is the phantom, not an answer.
#   64. Stability: no `DAGGER_DEAD_INSTANCE` before decision 2000.  If it appears
#       anyway the instance death is real and independent of this session's process
#       kills, and goal item (4) (3 h continuous) needs its own fix first.
#   65. Rescue: when the War Factory is lost, a later `build-role` press must name
#       it and put it back on the map, and survival must beat the 1750~2200 decision
#       band the long6k teacher matches died in.  Iron rule unchanged (no executed
#       harvester order) and at least one `verdict=win`; if the base grows and every
#       episode still loses, BUILD was a capability gap and not the loss cause, and
#       stage C is the route.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=build4
EPS=2
STEPS=6000

echo "===== teacher_${TAG} preflight $(date) ====="
for i in env126 env127; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 2 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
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
