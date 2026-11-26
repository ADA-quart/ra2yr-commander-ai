#!/bin/bash
# Goal item (4): one continuous match of ~3 h of engine time -- engine never
# restarted underneath us, and no harvester order ever executed.
#
# Harness choice.  The criterion is stated as `DAGGER_RESTART`, and
# `eval_commander_v2.py` requires `--model` and has no `--exec`, so the eval side
# cannot play the rule teacher at all.  `dagger_commander.py --exec teacher` runs one
# continuous match per process -- there is no episode loop in it (`for step in
# range(args.steps)` at dagger_commander.py:304); the ep loop in _teacher_build*.sh is
# what restarts the process between episodes -- so this script must NOT wrap it in one
# either.  What is load-tested here is engine + bridge + status pump + placement +
# production + the recorder buffer over three hours, which has to be answerable even
# if stage C never yields a policy worth playing.  Once the c2 judge names a policy,
# re-run the same shape through eval_commander_v2 with --model and that becomes "the
# thing that will face the user".
#
# 80000 decisions at the measured ~6.2 decisions/s (1500 decisions / 241 s) is
# ~12900 s = ~3.6 h.  Records flush to the .npz every 200 decisions (#43), so a
# teardown crash cannot eat the match.
#
# Marker semantics that decide the verdict (dagger_commander.py:334-349): DAGGER_RESTART
# fires when the frame counter goes *backwards*, i.e. the scenario reloaded, and the
# harness then `break`s.  An end-of-match reload by the engine is therefore reported
# exactly like a mid-match reload, so the pass condition is an ordering, not a count:
# at most one DAGGER_RESTART and it must follow the episode's DAGGER_TERMINAL line.  A
# RESTART with no preceding TERMINAL is the failure mode that scored three long6k
# matches as draws on 2026-10-21.
#
# Verdicts:
#   76. No mid-match restart: DAGGER_RESTART count <= 1 and it comes after
#       DAGGER_TERMINAL; DAGGER_DEAD_INSTANCE count == 0; `frame=` advances
#       monotonically across the sampled DAGGER_STATE lines; poc_result.txt keeps
#       growing (the only per-frame trace that survives map load).
#   77. Iron rule: zero `exec=HARVEST` anywhere in the log.  Harvesters self-cycle from
#       birth and any press on one freezes the economy (task #42); the execution layer
#       is supposed to filter them out, and this is the check that it still does.
#   78. Capability, not only survival: `bld=` in the last third must exceed the opening
#       count and `money=` must move in the second half.  Three flat hours on five
#       scenario buildings and a parked bank is a stability pass and a capability fail,
#       and those have to stay distinguishable.
#   79. Result: `DAGGER_TERMINAL verdict=win` is what closes item (4) for the teacher.
#       A loss after >=3 h still passes 76-78 and localises the remaining gap to
#       tactics rather than to the stack.
#   80. The recorder survives its own buffer: the .npz exists, is non-empty, and its
#       sample count keeps advancing across the incremental flushes.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
# env126 is not a usable default: build4 (2026-10-22) got 15 connect failures on its WS
# port 14647, 2x DAGGER_OPENING_TIMEOUT and exit=5 without ever attaching, so an arm
# there measures nothing.  env127 is the bench instance.
INST=${INST:-env127}
MAP=${MAP:-arctic_circle}
DIFF=${DIFF:-0}
STEPS=${STEPS:-80000}
TAG=long3h

echo "===== ${TAG} preflight $(date) ====="
m=$(md5sum instances/$INST/libra2yrcpp.dll | cut -d' ' -f1)
echo "$INST md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
[ "$m" = "$CANON" ] || exit 1
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 2 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/dagger_commander.py env/actions.py env/ra2_env.py || exit 1
LOG=runs/dagger_${TAG}_${INST}.out.log
echo "inst=$INST map=$MAP diff=$DIFF steps=$STEPS est_s=$(( STEPS * 16 / 100 ))"
: > "$LOG"
RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
  --instance "$INST" --map "$MAP" --exec teacher \
  --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
  --ai-difficulty "$DIFF" --handicap 0 --scenario none --frame-skip 10 \
  --out "runs/dagger_${TAG}_${INST}.npz" >> "$LOG" 2>&1
echo "===== ${TAG} ${INST} exit=$? $(date) =====" >> "$LOG"
