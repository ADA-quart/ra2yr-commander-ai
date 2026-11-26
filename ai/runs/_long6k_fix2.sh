#!/bin/bash
# Long-game verdict for the BUILD + army-conversion fixes (task #45/#49/#48).
#
# spend1 (2026-10-22) adds three teacher-side changes on top of the above, and
# the verdicts for those are the ones listed last:
#   6. Queue brake: the mask now subtracts what the factory queues have already
#      promised (`_production_backlog`), so `DAGGER_PRESS` may not repeat one
#      item across hundreds of decisions the way buildtrace env1 pressed IFV 584
#      of 1000 times while the bank fell 14200 -> 2.
#   7. Miner expansion: `MINER_CAP=2` lets income buy income (buying is not
#      ordering; `_select_units` still drops every harvester).  `DAGGER_STATE
#      miners=[...]` must reach length 2 in a match that lasts past ~400
#      decisions, and the credit slope per decision must beat 5.0.
#   8. Surplus spending: `SPEND_SURPLUS=6000` unfreezes production above the army
#      cap.  long6k_fix3 env1 parked at 65 mobile / 47 ready for 1050 decisions
#      while credits climbed 1900 -> 8400 and the AI took the Construction Yard;
#      `mobile=` must keep climbing past 65 once the bank passes 6000.
#      spend1 verdict: passed (miners 2-3, money floor 3470-3910, env1 mobile=110)
#      yet still 8/8 `verdict=loss own_bld=0` -- so conversion was not the loss.
#
# spend2 (2026-10-22) is the armour-aware purchase order from _first_item
# (`_combat_table` / `_enemy_armor` / `_combat_score`), driven by the guard1 env2
# defence trace: at step 1450 the raid stood on the base with `army_near=77,
# d_army_med=4.2` and 5 buildings, and by step 1500 the army had become 36 units
# and 3 buildings.  The army was there and still lost the exchange because price
# ordering bought Attack Dogs (rulesmd Verses = 0 against every armour) and 30x
# "ZZZ Chem Spray Infantry" (a MultiMissile carrier with damage=0, cooldown=0).
#   9. `DAGGER_PRESS` item mix: while the enemy fields armour, no new purchase
#      may be a zero-damage type -- grep the press lines for `Attack Dog` and
#      `ZZZ` and require the count to stay near zero, with tanks (Rhino / IFV
#      class) taking the surplus instead.
#  10. The exchange goes the other way: at the step where `DAGGER_DEF enemy_near`
#      first goes non-zero, `army` must not fall by more than half within the
#      next 50 decisions and `bld=` must hold.
#  11. Outcome: at least one of the 4 episodes must end `verdict=win`, or with
#      `own_bld>0` -- a razed base again means composition was not the loss either
#      and the next move is the results-driven stage, not another teacher rule.
#      spend2 verdict: FAILED on all three.  4/4 `verdict=loss own_bld=0`, deaths
#      at step 1043/1436/1586/1834 -- earlier than fix3.  The logs named the two
#      mechanical causes the place1 batch now tests:
#  12. Placement (env2 spend2): `PLACE_DBG ... limbo=1 done=0:code=1:spots=31`
#      twice and then silence.  place_pending picked `argmax` of the candidate
#      list, i.e. the same cell every step, so one refusal burned the whole retry
#      budget and the finished building stayed in limbo forever.  It now walks the
#      list (farthest cell first, as before, then rotates) with 3 tries per step.
#      `PLACE_DBG placed>=1` must appear more than the 2 times per episode that
#      spend2 managed, and `:code=1:idx=` must show different idx values.
#  13. Purchase bar (env2 spend2): `Soviet Engineer` was pressed 390 of 1065
#      decisions -- rulesmd damage=1, cooldown=2, 500 credits -- because the value
#      order was taken only among the slots not already queued.  The bar is now
#      measured against everything the factory can make (MIN_PURCHASE_FRACTION).
#      The engineer/dog histogram must collapse while `mobile=` still grows.
#  14. Both spend2 and fix3 leave the base at its 5 opening buildings while the
#      enemy reaches 21-36 (`buildings_by_house`): no rule builds anything once
#      the four roles stand, so there is no turret line and no second refinery.
#      If place1 still dies with bld<=5, the teacher is out of rules to try and
#      stage C (PPO with the BC prior) takes over, per the approved A->B->C route.
#
# fix4 (2026-10-22) tests the two things bar1's own logs named, and bar1's
# verdict (4/4 loss, deaths 1387/2040/2200/~1150, engineer spam gone, placement
# working on env3) is that composition was fixed and the base still never grew:
#   15. False blacklist.  bar1 env3 pressed a structure exactly twice in 2000
#       decisions (DAGGER_PROD step=0 and step=50, both while `fac` rows were
#       busy) and `illegal=6` then sat at 6 for the rest of the match.  The
#       produce probe only accepted "money fell or a limbo object appeared", but
#       `_production_backlog` documents that the engine charges a queued item on
#       *delivery*: an order that queues behind others is taken, not refused.
#       Queue membership now counts as acceptance.  `illegal=` must stay well
#       below 6 and every `ADAPTER_BAN item=` line must name a type that was
#       genuinely never queued.
#   16. Refusal reason.  `ResponseCode` is only OK/ERROR, so the debug line now
#       carries `err=<engine text>` and `t=0x<technotype>` (Object has no id or
#       name field -- that is why every bar1 label read `?:?:`).  Read the err
#       text: occupancy wording means pick different cells, object/state
#       wording means place_pending is being handed a non-placeable object.
#   17. Expansion.  With the blacklist gone the teacher must order more than two
#       structures per episode and `DAGGER_PROD bld=` must pass the 5 opening
#       buildings in at least one episode.  If it still cannot, base growth is
#       the teacher's rule set and not the plumbing, and stage C takes over.
#      fix4 verdict: 8/8 loss own_bld=0 (864..2391), and the new `err=` field
#      answered criterion 16 outright: every one of the 327 refusals read
#      `limbo=1 done=0 ... err=completed object <ptr> not found from any factory`
#      -- the DLL's own guard, `src/commands_game.cpp` place_building, requires a
#      factory row with `completed()`, which is `progress_timer ==
#      PRODUCTION_STEPS(54)`, while the finished structure sits in limbo on
#      `OnHold`.  So placement was refused by the bridge, not by the map.
#
# fix5 (2026-10-22) runs against the rebuilt bridge
# (`libra2yrcpp.dll` md5 5572d0f05d3d403220a0cfd9286d6b80, both place_building
# guards now accept `(completed() || on_hold())`; the previous build is kept at
# instances/libra2yrcpp.dll.bak_81f42d6), plus the queue-aware probe:
#   18. The `not found from any factory` refusal must disappear and `PLACE_DBG
#       placed=1` must beat fix4's 4/4/20/19 per instance.
#   19. `hold=` on the lines that DO place names the state a finished structure
#       is really in; if only hold=1 places, `OnHold` is the pending-building
#       signal and `completed` should be dropped from the guard entirely.
#   20. Expansion: `DAGGER_PROD bld=` must pass 6 (the best any batch has managed)
#       in at least one episode and at least one episode must end `own_bld>0`.
#       If structures place and the base still stays at its opening size, the
#       remaining gap is the teacher's rule set and stage C takes over.
#
# What is being falsified, one bit per episode:
#   1. DAGGER_PLACED appears and DAGGER_PROD bld= grows past the scripted
#      opening -- until 2026-10-22 place_pending was handed the StateManager
#      instead of the protobuf State, raised AttributeError 42/42 times behind a
#      bare except, and no native episode ever placed a building.
#   2. DAGGER_PLACE_ERR stays absent (a silent re-break of the same call).
#   3. The bank converts: mobile= climbs past the ARMY_CAP=60 / VEHICLE_TIER
#      behaviour instead of parking at 30 units with 16000 credits (mob1 env2).
#   4. Outcome vs AIDifficulty=0 inside 6000 decisions, no DAGGER_RESTART, and
#      no harvester order anywhere (miner iron rule).  The verdict is read from
#      DAGGER_TERMINAL (the DLL's own terminal_seq/terminal_kind), not from the
#      protobuf house flags, which stay 0 in a real match.
#   5. The bank keeps a floor: the factory queue is now subtracted from it
#      (NativeCommanderAdapter._production_backlog), so money must not sit at
#      0-160 for a thousand decisions the way buildtrace env1 measured, and
#      DAGGER_PRESS must not repeat one item across consecutive decisions.
#
# 6000 decisions ~ 16 min of wall time per episode (1500 decisions measured
# 241 s), 4 instances in parallel -> ~16 min per episode round.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG="${1:-long6k_fix2}"
STEPS="${2:-6000}"
EPS="${3:-1}"

# fix6 (2026-10-22) runs against bridge md5 c6431a92ad3d24e9656601a1931e143c and
# a place_pending that only accepts in-limbo *buildings*.  fix5 readout:
#   18. FAILED as written.  `not found from any factory` survived (48/95/51/48 per
#       instance) because the guard now also had to pass `on_hold`, and the engine
#       clears both `progress_timer` and `OnHold` when it delivers a structure into
#       limbo.  Replaced with `in_limbo && pointer_house == current_player`.
#   19. `hold=` named nothing: every refusal line was `limbo=1 done=0 hold=0`.
#   20. Partially met and misleading: env2 logged 41 accepted placements while
#       `DAGGER_DEF bld=` stayed at its opening value 5 for 2100 decisions -- the
#       accepted commands all named units, because `f.completed` (progress==54) is
#       also true for a war factory between two queued items.  All eight episodes
#       still ended `verdict=loss own_bld=0` (deaths 673/877/1258/1573/1647/1785/1899).
# So the fix6 readout is:
#   21. `not found from any factory` must be gone and the new refusal text, if any,
#       must be `is not in limbo` / `owned by .. not this house` -- either one is a
#       python-side bug, not a map problem.
#   22. `DAGGER_DEF bld=` must leave 5: at least one episode has to reach >= 8, and
#       `PLACE_DBG placed=[1-9]` lines must name building type pointers only (no
#       unit-type pointer may appear in a line that reports placed>0).
#   23. If the base does grow and the match still ends `own_bld=0`, the remaining
#       gap is defence, not construction: read `DAGGER_DEF enemy_near`/`d_enemy_min`
#       at the decision the count peaks, then go to stage C (PPO with the BC prior)
#       instead of tuning the teacher's build rules again.
#
# fix7 (2026-10-22) is the first batch that runs with the state pump supervised
# (`env/ra2_env.py::_supervise_manager`), i.e. the first batch whose rules see a
# live gRPC GameState instead of the snapshot frozen at the moment
# `Manager.mainloop` died on a mispaired reply.  buildprobe4/5 (2026-10-22)
# settled the construction question separately and it is NOT a python bug:
#   - the produced structure really is in limbo (the ring returns code 90 =
#     Proximity/CanPlaceHere, never 25 = "not in limbo"),
#   - `place_pending` gets `result_code=0` 7-8 times per episode,
#   - and yet `bld=` stays at its opening 5 and not one credit leaves the bank,
#     because `result_code=0` only proves `EventClass::AddEvent` queued the
#     NETWORK_EVENT_Place record.  Both event queues read empty at every sample,
#     even for Produce, which does work, so the event observable is edge-triggered
#     and useless here: placement is dead inside the engine's event handling, not
#     in the bridge's guards, and needs a native entry point, not another rule.
# So fix7 judges only the pump, and it is the last teacher-side batch on purpose:
#   24. Pump health: `RA2_STATE_PUMP` may appear a couple of times per episode
#       (restarts>0 is fine) but the `DAGGER_DEF` decision counter must keep
#       moving -- fix6's signature was a frame/bld that froze mid-episode.
#   25. Outcome with live state: every rule (backlog, army, defence, enemy_near)
#       was tuned against a frozen cache for eight batches.  At least one episode
#       must reach 6000 decisions, or end `own_bld>0`, or end `verdict=win`.
#   26. Death curve vs fix5/fix6 (673/877/1258/1573/1647/1785/1899/2100): if the
#       deaths do not move later, the stale cache was not the loss either, and by
#       criteria 17/20/23 the teacher is out of rules -- stage C (PPO with the BC
#       prior `runs/commander_bc2.pt`) takes over and no further teacher batch is
#       allowed.
#      fix7 verdict (2026-10-22): 24 passed (frames advanced, restarts=0,
#      bad_replies=0 on every instance).  25 FAILED: 8/8 `verdict=loss own_bld=0`,
#      0 wins, nobody reached 6000.  26 gave a mixed answer -- deaths at
#      632/839/1093/1125/1408/2067/2195/2985, i.e. the best survival (env2 ep1,
#      2985) passed fix5/fix6's 2100 while four episodes died earlier than before.
#      So the frozen cache was not the loss either.  Teacher rule rounds are
#      closed; what is left is the mechanical gap the teacher could never cover:
# no native build entry.  runs/_buildprobe6.sh tests bridge build
# 694062f2113a644d8b5c776e7a7d343a for exactly that:
#   27. One of RA2YRCPP_PLACE_MODE 0/1/2 must move the DLL's own
#       `HouseClass::CurrentPlayer->Buildings.Count` (the PLACE_WATCH line logs
#       it per event, read from the game thread, not from the protobuf cache)
#       and charge the item's cost.  Whichever mode does it becomes the native
#       build entry for the teacher and for stage C.
#   28. If all three leave `bld` where it is, the difference between `exec=1`
#       with `in_outlist=0` (engine consumed the event and ignored the payload)
#       and the event still sitting in the OutList (queue never drains) says
#       which side to stop poking: the former is a payload dead end, the latter
#       means the spawner never runs the event executor at all.  Either way the
#       answer is read from ra2yrcpp.log, not from result_code.
run_worker() {
  local INST=$1 MAP=$2 DIFF=${3:-0}
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=${DIFF} =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty "$DIFF" --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
  done
  echo "===== ${TAG} ${INST} DONE =====" >> "$LOG"
}

run_worker env1 arctic_circle &
run_worker env2 arctic_circle &
run_worker env3 dry_heat &
run_worker env4 dry_heat &
wait
echo "===== ${TAG} DONE ====="
