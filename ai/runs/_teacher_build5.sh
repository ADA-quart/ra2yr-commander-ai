#!/bin/bash
# Does a refused PRODUCE press now get blacklisted instead of re-pressed forever?
#
# build4 (2026-10-22, env127) died at decision 771 and 822 with the bank *rising*
# (12600 -> 18600), and the reason is one line of `_queue_is_full`:
#
#     for row, pending in zip(factories[:, 0], queue):
#         if int(row) == own and ... : return False
#     return bool(factories.size)          # <-- the bug
#
# `factories` carries a row for every house that is producing *right now*.  From
# step 250 to 450 nothing of mine was in flight (`fac=0 busy=0 queued=0`), the loop
# found no own row, and the fallthrough read the *computer's* rows as "my queue is
# full" -- so `_resolve_produce_probe` blamed the refusal on a lack of room, skipped
# `illegal_items.add`, and the ADAPTER_BAN line printed anyway with qfull=1.  Twelve
# consecutive 40-decision probe windows were spent on the same dead `Chrono Ivan`
# button (ban lines 3-14 of that log), `ready` fell 10 -> 2, `dead` climbed to 141.
# PPO c1 env2 shows the identical phantom in an independent run: `item=Green Building
# cost=100 money0=950 money=2050 qfull=1`.
#
# `_queue_is_full` now answers only about my own rows: no own row => not full => the
# item is blamed and blacklisted.  Offline suite passes (`COMMANDER_TEACHER_OK`), and
# it already covers the qfull=0 path.
#
# One variable: the teacher's base-scaling gap (task #62, `bld` frozen at 6) is
# deliberately NOT touched here, so a still-constant `bld` is an expected reading and
# not a regression.
#
# 4 instances x 2 episodes, 6000 decisions each, one easy (AIDifficulty=0) computer,
# build md5 406943897aba300b8f0ad354eca653e3, same flags as build4:
#   env127 arctic_circle  env4 dry_heat  env3 arctic_circle  env5 dry_heat
#
# Verdicts:
#   66. A refused press is banned once, not twelve times: no item name may appear in
#       two `qfull=1` probe-expiry lines inside one episode.  If a name repeats, the
#       ownership read (`factories[:,0]` vs `_own_house`) is wrong too, and the next
#       step is a pointer-space probe rather than another game.
#   67. Production actually lands: `illegal=` grows monotonically through the opening,
#       `press=` names change after each ban, and `mobile`/`ready` rise with the bank
#       instead of decaying.  Money drops of >= the item cost are the hard evidence.
#   68. Survival: the episode must beat build4's 771 / 822 decision deaths.  `verdict`
#       at DAGGER_TERMINAL is the number that matters; win is the goal, but a longer
#       loss with a growing army still confirms the channel.
#   69. Regressions: no DAGGER_OPENING_TIMEOUT, no DAGGER_RESTART, no executed
#       harvester order (iron rule), no DEAD_INSTANCE, no connect-failure arm (env126
#       was void last time for that reason and is parked here).
#   70. `bld` is expected to stay flat at ~6.  Record it; it is task #62's baseline,
#       not this batch's failure.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=build5
EPS=2
STEPS=6000

echo "===== teacher_${TAG} preflight $(date) ====="
for i in env127 env4 env3 env5; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 2 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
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

run_worker env127 arctic_circle &
run_worker env4 dry_heat &
run_worker env3 arctic_circle &
run_worker env5 dry_heat &
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
