#!/bin/bash
# Can the base grow past six structures?
#
# SCOPE CORRECTION, written down because the first draft of this batch was wrong.
# The draft claimed build4 lost its Allied Barracks by step 500 and that
# `_already_producing`'s yard-busy clause therefore hid the rebuild path.  The log
# says otherwise, and the check is the `bld=` field on the press-diagnostic lines
# (dagger_commander.py:540), not DAGGER_STATE, which has no building list at all:
#
#   step=0   press=Allied Service Depot legal=36 illegal=0 fac=0 busy=0 queued=0 bld=[Barracks, Construction Yard, Ore Refinery, Power Plant, War Factory]
#   step=100 press=Chrono Commando      legal=35 illegal=1 fac=1 busy=1 queued=1 bld=[Barracks, Construction Yard, Ore Refinery, Power Plant, Service Depot, War Factory]
#   step=150 press=Chrono Ivan          legal=35 illegal=2 fac=1 busy=1 queued=1 bld=[same six]
#
# So the base was *complete* from step 100 to its death at 771, where
# `DAGGER_TERMINAL own_bld=0` arrived with the computer holding 22 and 32
# buildings.  Two consequences:
#   1. `build-role` never fired in build4 because BUILD_ROLES=(-1,-6,-3,-2) wants
#      exactly one of each role and all four stood -- `_missing_role_item` had
#      nothing to rebuild.  The clause was not the blocker there, and this batch
#      cannot be scored by watching for `build-role`.
#   2. The real capability gap at the loss is ratio, not recovery: 6 structures
#      against 22-32.  Money was not the limit (the bank sat at 15-18K), and no
#      rule ever asked for a second refinery or factory.
#
# What the yard-busy clause DOES still cost is exactly this expansion, because
# `_missing_role_item`'s candidate filter and `_first_item`'s building branch both
# call `_already_producing(item)`, and that function contains a clause written when
# `factories[:,4:8]` was still believed to be DLL padding:
#
#     if building and (int(fac[2]) or int(fac[3])) and self._is_base_type(...):
#         return True
#
# `fac[1]` is the *producing building's* pointer, not the ordered item's, so with the
# yard row busy -- `fac=1 busy=1 queued=1` above, i.e. the normal state once a base
# works -- it reports every structure in the catalog as already in production.  A
# second refinery could never be ordered through it.
#
# THE CHANGE UNDER TEST (one channel, two halves, because neither half is observable
# alone: the rule makes the press, the adapter lets it land):
#   A. adapter: drop the blanket clause; replace it with the per-item in-flight gate
#      (`_pending_press` already records the one accepted order and its money, so the
#      buildprobe env1 case -- 25 presses of the same Allied Service Depot -- stays
#      suppressed by item id instead of by "the yard is busy, so nothing is buildable").
#      The precise checks that remain: same type in `_production_backlog()`, same type
#      limbo, same type as the row's own object.
#   B. teacher: a scale rule that orders a 2nd Ore Refinery and then a 2nd War Factory
#      while the bank is healthy, ranked after `build-role` and before unit purchases.
#      BUILD_ROLES itself stays one-per-role: a razed barracks must still be rebuilt
#      before a second one is wanted.
#
# If this fails, the log separates the two halves on its own: no `build-scale` entry in
# DAGGER_REASONS = rule problem; `build-scale` present but `bld=` stuck at six with
# `already-producing`/`qfull` on the press lines = adapter problem.
#
# 4 instances x 2 episodes, 6000 decisions, AIDifficulty=0, md5 406943897aba300b8f0ad354eca653e3:
#   env3 arctic_circle  env5 dry_heat  env4 dry_heat  env1 arctic_circle
# env127 is listed last and only if it is connectable: build5 saw `connect failed
# (try 8/15)` on its tunnel port with 0 presses, and a 0-press arm measures nothing.
#
# Verdicts (all against fields this harness really prints):
#   71. `build-scale` appears in DAGGER_REASONS and the `bld=` list reaches >= 8
#       entries (a 7th and 8th structure) at least once in >= 4 of 8 episodes.
#   72. The new structures are the ordered ones: Ore Refinery count >= 2 in `bld=`.
#       If `bld=` grows but only with Sandbags/Fence-type filler, `_first_item`'s
#       cheapest-building preference is still in charge and the scale rule lost.
#   73. The economy is not spent on it: `money=` keeps a floor above the reinvest
#       threshold in second half, and miner count (`miners=[...]`) does not fall --
#       a second refinery without a second harvester is a queue, not an income.
#   74. Storm hygiene inherited from build5: no item name in two `qfull=1` ADAPTER_BAN
#       lines in one episode, and no single (mode,item) press streak longer than ~20.
#   75. Survival improves or is explained: beat build4's 771/822, or the terminal line
#       shows the loss with `bld=` >= 8 (capability found, defence still open).
#   76. Iron rules: zero executed HARVEST orders, no DAGGER_OPENING_TIMEOUT, no
#       DEAD_INSTANCE, and any DAGGER_RESTART judged by ordering against
#       DAGGER_TERMINAL (after the terminal = a clean restart between episodes).
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=build6
EPS=2
STEPS=6000
ARMS=${ARMS:-"env3:arctic_circle env5:dry_heat env4:dry_heat env1:arctic_circle"}

echo "===== teacher_${TAG} preflight $(date) ====="
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
# build5's arms must be gone before a batch that edits the adapter is launched.
[ "${N:-9}" -le 0 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
echo "compile=OK"
"$PY" env/_commander_teacher_test.py || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }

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

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
echo "===== TEACHER_${TAG} DONE $(date) ====="
