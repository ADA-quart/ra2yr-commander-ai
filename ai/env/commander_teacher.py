"""Rule teacher v0 for the 8-head commander contract.

It is deliberately shallow: the point is to generate legal, diverse labels
for the first BC/DAgger pipeline, not to claim a strong RA2 player.  All
decisions are made from the same fair mask the learner will see.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from .commander_contract import (CommandMode, CommanderAction, GroupMode,
                                  QueueKind)
from .native_commander_adapter import (DOG_PRESS_CAP, NATIVE_MISSION_RETURN,
                                       OBJECT_IS_BUILDING)


@dataclass
class TeacherDecision:
    action: CommanderAction
    reason: str


class Scenario(IntEnum):
    LOW_ARMY_DEFEND = 0
    VISIBLE_ENEMY_ATTACK = 1
    NO_ENEMY_HARVEST = 2
    LOADED_RETURN = 3
    BASE_THREAT = 4
    PRODUCE_BUILD = 5
    SCOUT = 6


# Negative prerequisite group codes, as pyra2yr's StateContainer numbers them.
BUILD_ROLES = (-1, -6, -3, -2)

# Base expansion: which roles are worth a second copy, how many of each to
# stand, and what has to be true before a structure out-ranks a unit.  Power
# first: one plant leaves the base under-powered once refinery, barracks,
# factory and depot stand, and low power halves every production queue.  Then
# refinery (-6) before factory (-2); the yard is not scaled.  The army floor
# exists because the map opens with 20000 credits, so a money gate alone would
# spend the first surplus on a second refinery before a single soldier stood up.
SCALE_ROLES = (-1, -6, -2)
SCALE_TARGET = 2
SCALE_MIN_ARMY = 10
# Per-role standing target; `_scale_item` reads this instead of the flat
# SCALE_TARGET.  Refineries are re-driven below once MINER_CAP is known (one
# dock per refinery serves two harvesters), everything else keeps 2.

# How many times to press the construction vehicle's deploy at one cell before
# calling that cell dead, and how many cells the rescue may try before it stops.
# See `_rescue_deploy_presses`.
RESCUE_DEPLOY_TRIES = 2
RESCUE_CELL_MAX = 3
# A construction vehicle deploys into a yard whose footprint is a 3x3 square
# centred on the vehicle's own cell: probe 2026-10-24 put an MCV at (72,210)
# and the Construction Yard rose anchored at (71,209).  The engine refuses the
# deploy when any cell of that square is blocked -- terrain (a cell only the
# vehicle itself could reach), a standing structure, or a friendly unit whose
# move order already reserved the cell.  So the rescue screens the square and
# walks the vehicle to a clear one: `DEPLOY_FOOTPRINT` is the halo either side,
# `DEPLOY_SPOT_RADIUS` how far it will look, `DEPLOY_MOVE_TIMEOUT` /
# `RESCUE_MOVE_REISSUE` the walk's patience.
DEPLOY_FOOTPRINT = 1
DEPLOY_SPOT_RADIUS = int(os.environ.get("RA2_DEPLOY_SPOT_RADIUS", "12"))
DEPLOY_MOVE_TIMEOUT = 300
RESCUE_MOVE_REISSUE = 120

# Static base defense.  Every long match has lost the yard between decision 700
# and 1350 to a Computer push that walked in while the field army was somewhere
# else; target12's four arms all ended with ``own_bld=0`` and 27-40 enemy
# structures standing.  The tier-1 emplacements (rulesmd [GAPILL] "Allied Pill
# Box" / [NALASR] "Soviet Sentry Gun", Cost=500, TechLevel=1,
# Prerequisite=Barracks+ConYard) are bought once the four base roles stand and
# before any expansion: they are cheap enough to rebuild after a raid, and they
# shoot without being told to.  Four, not two: target13 (2026-10-22) built the
# pair in all eight episodes and still lost the yard -- two 500-credit guns
# covering one approach do not stop a wave that arrives from two directions.
# rulesmd gives the Pill Box 22.4 dps against light armour for 500 credits, so
# this is also the cheapest army the bank can buy.
DEFENSE_TARGET = int(os.environ.get("RA2_DEFENSE_TARGET", "4"))
# The siege tier is budgeted apart from the plain ground ring: four Pill Boxes
# answer infantry and light armour but lose to a tank column, and round25
# (2026-10-24) never put a Prism on the map in any arm even with the tech line
# standing.  rulesmd `[PrismSupport]` lets towers chain +150% per neighbour
# within 8 cells (up to 8), so three are the smallest ring worth placing.
PRISM_TARGET = int(os.environ.get("RA2_PRISM_TARGET", "3"))
DEFENSE_RESERVE = 1500
DEFENSE_NAMES = ("pill box", "pillbox", "sentry gun", "sentrygun")

# Air defense layer.  doctrine1 env5 (2026-10-24) put 49 units on one cell and
# lost all 49 in 200 decisions to three Kirov airships while the enemy's own
# unit count went 38 -> 40: no ground weapon the teacher bought could reach
# them.  rulesmd prices the answer -- [NASAM] Allied Patriot Missile 1000
# credits, RedEye2 75 damage at range 12; [FV] IFV 600 credits, HoverMissile
# 25 at range 6; [GGI] Guardian GI 400 credits, MissileLauncher 40 at range 8
# -- and its own skirmish AI runs `AARatio=.14`, `AALimit=10`,
# `AlliedBaseDefenses=GAPILL,ATESLA,NASAM`.  The teacher built zero of them,
# because DEFENSE_NAMES holds only the two ground emplacements and an
# anti-air missile has no damage row against any tank armour.
AA_NAMES = ("patriot",)
# round25 control switch: 0 restores the pre-25 behaviour in one place -- name-
# only AA recognition, the constant 16-cell ring, and the cheapest-defense pick
# -- so the four-arm batch has a real counterfactual for the table-driven rules.
DEFENSE_TABLE = os.environ.get("RA2_DEF_TABLE", "1") != "0"
# aa1 (2026-10-24) built the static layer before any aircraft existed and paid
# for it out of the army: env1/env2 fielded 4 Patriots by step 1500, `pocket_min`
# sat at 0 from step 500 and army peaks fell to 18/15 against a control's 31.
# A Patriot is dead money until a Kirov is on the board, and `_air_seen` latches
# for the rest of the match once one is.  The 4 emplacements are still bought,
# just when they answer something.
AA_TARGET = int(os.environ.get("RA2_AA_TARGET", "0"))
# One Patriot, not four.  rulesmd `[NASAM]` is -50 power for a 1000-credit,
# air-only 12-cell gun, and 26-C env2 dipped to -60 twice while the AA budget was
# still asking for four of them (the Advanced/Nuclear reactor that would pay for
# it is Soviet; the Allied side has +200 plants).  The mobile layer is the cheap
# AA: `[FV]` HoverMissile 25x2 at range 6 and Guardian GI `[MissileLauncher]` 40
# at range 8, both 0 power -- which is what the same round bought anyway
# (`_aa_weapon_damage/cost` ranks GGI above IFV).  A single emplacement stays for
# the reach the mobile guns do not have.
AA_TARGET_AIR = int(os.environ.get("RA2_AA_TARGET_AIR", "1"))
AA_MOBILE_NAMES = ("ifv", "guardian gi")
AA_MOBILE_TARGET = int(os.environ.get("RA2_AA_MOBILE_TARGET", "6"))
# A static emplacement is skipped unless the standing grid can carry its draw
# and stay this far above zero.  A browned-out base is the one state where every
# rule here (production rate, radar, Prism charge) is worse than a hole in the
# AA ring, so power outranks the fourth Patriot.
AA_POWER_FLOOR = int(os.environ.get("RA2_AA_POWER_FLOOR", "100"))
# The AA flag is not capability.  ``[DOG] Secondary=VirtualScanner`` and
# ``[ENGINEER] DefuseKit`` are AA=yes at 0 and 1 damage, so round27b's
# ``aamob`` counted dogs, and the same picker bought BlackHawk Transports (rotor
# locomotor, a VehicleType) and Aegis Cruisers (MovementZone=Water) as the AA
# layer -- env5 pressed the helicopter twice for 3000 credits.  The floor is the
# line the role table draws: a weapon that can actually shoot an aircraft down.
# The switch keeps the round-27 control arm on the old flag-only read.
AA_FILTER = os.environ.get("RA2_AA_FILTER", "0") == "1"
AA_DAMAGE_FLOOR = 10.0 if AA_FILTER else 0.0

# Siege tech line: Construction Yard -> Refinery -> **Airforce Command** ->
# **Battle Lab** -> Prism Tank.  target21 (2026-10-22) fielded an army that
# reached 44.6 cells out and destroyed exactly one enemy structure before being
# annihilated at decision 1650-2850: infantry dies in the open, and a Prism
# kills a building from outside the tower's own range.  rulesmd `[Comet]` (the
# weapon on `[SREF]`, through `Weapon1=`) is Damage=100 / ROF=10 / Range=10
# while the two defenses that guard a base, `[Vulcan]` and `[Vulcan2]` (Sentry
# Gun / Pill Box), only reach 5.5 -- 4.5 cells of safe window, and the engine's
# own ATTACK stops the vehicle at its range, so no micro is needed.  The chain
# is 1000 + 2000 credits of buildings before the 1200 tank, and both are
# `TechLevel` structures the AI's own queue order never asked for.
# The needles carry the rulesmd section as a fallback in case the bridge reports
# type IDs instead of UI names.
TECH_CHAIN = (("airforce command", "gaairc"), ("allied battle lab", "gatech"))
TECH_MIN_ARMY = 10
TECH_RESERVE = 1500
# rulesmd: [GAPOWR] +200, [GAAIRC] -50, [GATECH] -100.  One plant covers the
# base as it stands; the chain adds -150 on top of it and a brownout halves every
# production queue -- which is how target18's army stopped existing while the
# bank climbed.  The second plant (build-scale's first role) goes up first.
TECH_MIN_POWER = 2

# A brownout is not something to manage later: [NASAM] is -50 each and the four
# the air layer buys are -200, against [GAPOWR] +200 apiece.  parallel1 env3
# (2026-10-24) stood three plants (+600) against three refineries, two factories,
# two Airforce HQs, a Battle Lab, four Patriots, a Barracks and a Depot (-635):
# the base ran at -35 for the whole endgame, the four Patriots never killed the
# three Kirovs, and 46 units went to 11 in 200 decisions.  Every build rule here
# adds load and none of them counted it.
POWER_RESERVE = int(os.environ.get("RA2_POWER_RESERVE", "50"))

# Sidebar wrench.  `ObjectClass::SetRepairState(1)` is a *mode* on the building:
# the engine spends credits per repair step and clears itself at full health, so
# the teacher only has to start it.  The player's own rule (2026-10-25) is that
# buildings are fixed with the wrench, not with engineers -- an engineer is a
# 500-credit unit consumed on entry.  A structure below REPAIR_HP of its rulesmd
# [strength] is a candidate; REPAIR_MIN_MONEY stays in the bank because a
# repair that empties it stops the army production the repair is protecting.
# 0.85 rather than 0.75: the adapter's repair mask only offers structures below
# 0.90, so a 0.75 trigger left the wrench dormant through every match in which
# the base was shelled without losing a structure outright (r36/r37: 0 building
# presses in 3 arms).  Waiting for a quarter health to be gone is the wrong bar
# for a yard that cannot be rebuilt.
REPAIR_HP = float(os.environ.get("RA2_REPAIR_HP", "0.85"))
REPAIR_MIN_MONEY = int(os.environ.get("RA2_REPAIR_MIN_MONEY", "500"))
# The mode persists until the engine finishes, so a re-press every decision is
# pure thrash (build5 env3 pressed DEPLOY 260 times for nothing).  Roughly half
# a minute of game time between presses on the same structure.
REPAIR_REPRESS_FRAMES = int(os.environ.get("RA2_REPAIR_REPRESS_FRAMES", "450"))

# Service Depot dock.  `Mission::Repair = 20` drives a damaged vehicle onto a
# `UnitRepair` structure, charges the owner per step and lifts a terror drone
# off the hull -- the only in-engine answer to a spider that has already parked.
REPAIR_VEHICLE_HP = float(os.environ.get("RA2_REPAIR_VEHICLE_HP", "0.85"))

# Home formation.  Every unit bought or delivered stands on the same cell, so a
# raider met one stack instead of a line -- the user's read of the 2026-10-25
# matches ("送的部队和建的部队也不知道在家里摆开阵型").  Idle combat units near
# the yard are posted on a ring, one per decision; a marching group is left
# alone and the same unit is not re-posted for GUARD_SPREAD_REISSUE frames.
GUARD_SPREAD = os.environ.get("RA2_GUARD_SPREAD", "1") == "1"
GUARD_HOME_CELLS = float(os.environ.get("RA2_GUARD_HOME_CELLS", "18"))
GUARD_POST_CELLS = float(os.environ.get("RA2_GUARD_POST_CELLS", "4.5"))
GUARD_POST_STRIDE = float(os.environ.get("RA2_GUARD_POST_STRIDE", "7"))
GUARD_POSTS = 8
GUARD_SPREAD_REISSUE = int(os.environ.get("RA2_GUARD_SPREAD_REISSUE", "450"))
# One post order per this many frames across the whole army, so an idle
# endgame does not fill the corpus with MOVE labels.
GUARD_SPREAD_INTERVAL = int(os.environ.get("RA2_GUARD_SPREAD_INTERVAL", "60"))
GUARD_POST_SLACK = 2.5


def _player_type_pointers(adapter) -> set[int]:
    """Types a player can field: both sides' units and structures declare a
    positive cost and a non-empty prerequisite.

    The shared-memory house table only fills the current player's row; every
    other row carries a null pointer (measured build6 env1: ``house_ptrs=
    ['0xe3a090','0x0','0x0','0x0']`` on every press of the match).  The
    ``factions`` name lookup in ``_enemy_targets`` therefore never sees an
    opponent entry, and its Neutral/Special filter cannot fire.  With the map
    fully discovered that turned every tree, civilian and oil derrick into a
    legal target: env1 read 66 "enemies" at step 0 on a map whose only neutral
    structures are four oil derricks, the nearest sat 15 cells from the base,
    and the army spent 1900 decisions shooting props while the Computer's 40
    buildings stood untouched.  A prop declares no prerequisite (or no cost);
    a tree is not in the catalog at all.
    """
    return {int(item.pointer_self) for item in adapter.items.values()
            if item.cost and item.prerequisites}


def _enemy_targets(adapter) -> list[int]:
    own = adapter.own_house
    factions = list(adapter.snapshot.get("factions", []))
    houses = adapter.snapshot.get("houses")
    names = {}
    if houses is not None:
        for row, house in enumerate(houses):
            if row < len(factions):
                names[int(house[0])] = str(factions[row])
    made = _player_type_pointers(adapter)
    objects = adapter._objects
    player_houses = {int(objects[slot, 2]) for slot in adapter.target_slots
                     if int(objects[slot, 1]) in made}
    out = []
    for slot in adapter.target_slots:
        house = int(objects[slot, 2])
        if house == own or house == 0:
            continue
        if house not in player_houses:
            continue
        if names.get(house) in ("Neutral", "Special"):
            continue
        out.append(int(slot))
    return out


def _type_name(adapter, type_ptr: int) -> str:
    for item in adapter.items.values():
        if int(item.pointer_self) == int(type_ptr):
            return str(item.name).lower()
    return ""


def _army_cell(adapter) -> Optional[tuple[float, float]]:
    """Centroid of the combat units -- the point an attack has to leave from."""
    slots = _combat_slots(adapter)
    if not slots:
        return adapter._base_cell
    xs, ys = zip(*(adapter._object_cell(s) for s in slots))
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _attack_priority(adapter, slot: int,
                     army_cell: Optional[tuple[float, float]] = None
                     ) -> tuple[int, float]:
    """Which enemy to shoot first, and at what distance from our army.

    Harvesters first, then soft structures, then base defences, then units.
    target16 env1 ep1 (2026-10-22) spent 227 attack-visible presses with 76
    units standing 41.7 cells out and destroyed **zero** enemy structures while
    enemy_bld went 5 -> 45 and its mobile arm 25 -> 81: the nearest structure
    on this map is usually a sentry gun, and a T1 blob that walks into a
    fortified ring trades the army for nothing.  The AI's income is what funds
    both the repair rate measured in probe2 (a sentry gun repaired 107 -> 400
    while our four survivors died) and the replacement stream.  A discovered
    miner is unarmed, 1400 credits, and usually away from the defences, so it
    is the cheapest kill that lowers the repair and replacement budget.

    Structures still outrank mobile units -- target7 killed enemy *units*
    (env1 25 -> 10) while its enemy_bld count rose 13 -> 38.  Defensive
    structures are demoted to the unit tier: they shoot back, repair, and sit
    inside each other's cover, which is the worst thing a straggling blob can
    be ordered onto.  Tiering the Construction Yard first was target8's
    mistake (probe1 stalled 7.8 cells out), so the yard is still reached after
    what shelters it is gone.
    """
    row = adapter._objects[slot]
    type_ptr = int(row[1])
    if _is_miner_type(adapter, type_ptr):
        tier = 0
    elif int(row[6]) & OBJECT_IS_BUILDING:
        tier = 2 if _is_defense_type(adapter, type_ptr) else 1
    else:
        tier = 3
    if army_cell is None:
        army_cell = _army_cell(adapter)
    if army_cell is None:
        return tier, 1.0e9
    ex, ey = adapter._object_cell(slot)
    return tier, ((ex - army_cell[0]) ** 2 + (ey - army_cell[1]) ** 2) ** 0.5


def _enemy_distance_cells(adapter, slot: int) -> float:
    if adapter._base_cell is None:
        return 1.0e9
    bx, by = adapter._base_cell
    ex, ey = adapter._object_cell(slot)
    return ((ex - bx) ** 2 + (ey - by) ** 2) ** 0.5


def _attack_allowed(army: int, enemy_mobile: int) -> bool:
    """Whether the field army may consider leaving the base at all.

    Both arguments are credits of units standing (``_force_value``), not heads:
    a GI and a Rhino are one unit each and 200 vs 900 credits, and target14 env3
    sat at 1.97 *heads* with an army worth several times the enemy's and never
    left.  This is only the door -- what walks through it is decided by
    ``_attack_target``, because this comparison cannot see the base the army
    would be walking into: 24 Computer structures and 17.6K hit points, the
    5.5-cell towers behind them and their ~8 hp/s repair.

    The door's ratio is the whole battlefield, and that is one gate too many
    once the target itself is priced.  r27b env3 (2026-10-23) held 38 units,
    25.9K credits against a 19.9K mobile enemy -- 1.30x, never 1.5 -- and pressed
    ATTACK 4 times in 2988 decisions while ``enemy_bld_hp`` climbed 5.2K ->
    31.5K.  ``_attack_target`` already requires 1.5x the pocket around the thing
    being attacked, so the global test is now a floor an out-produced army can
    still clear (parity by default through RA2_ATTACK_FLOOR).  The control arm
    keeps 1.5.
    """
    floor = ATTACK_FLOOR_RATIO
    return army >= ATTACK_VALUE and army >= floor * enemy_mobile


COVER_MARGIN = 4.0


def _local_band(may_attack: bool, committed: bool,
                air: bool = False, cover: float = 0.0) -> float:
    """How far out a fight in our half may be picked with the army we have.

    aa1 env2 (2026-10-24) ordered attack-field on one conscript 26 cells out on
    decision 125 -- the whole 14-unit opening army -- and ``army`` was 0 by
    decision 250; it did not pass 9 for the next 1800 decisions.  The 30-cell band
    exists so a real force is not pinned by a picket, but a force that cannot yet
    pass ``ATTACK_VALUE`` is the only mobile defence the base has, so it holds the
    16-cell ring the static guns cover.  A committed push keeps the wide band.

    Air pins the band at the ring for good: the Patriot battery reaches 12 cells
    and the army cannot shoot back at all.  parallel1 env2 (2026-10-24) had four
    Patriots standing by step 1400 and still lost 37 -> 18 units to two Kirovs
    over 200 decisions, because ``army_near`` was 0 -- the fight was outside the
    battery's reach.  Neither picket nor push is worth a bombing run in the open.
    """
    ring = BASE_THREAT_CELLS if cover <= 0.0 else cover + COVER_MARGIN
    if air:
        return ring
    return ENGAGE_CELLS if (may_attack or committed) else ring


def _pocket_rows(adapter, enemies):
    """(slot, cell, is_building, credits) for every visible enemy object.

    Credits come from the same rulesmd rows ``_force_value`` sums, so a target's
    pocket and the army that attacks it are measured in one currency.
    """
    name_of = {int(item.pointer_self): str(item.name)
               for item in adapter.items.values()}
    table = _combat_table()
    rows = []
    for slot in enemies:
        slot = int(slot)
        type_ptr = int(adapter._objects[slot, 1])
        row = table.get(name_of.get(type_ptr, ""))
        cost = int(row.get("cost") or 0) if row else FALLBACK_UNIT_VALUE
        rows.append((slot, adapter._object_cell(slot),
                     bool(int(adapter._objects[slot, 6]) & OBJECT_IS_BUILDING),
                     cost))
    return rows


def _defence_reach(adapter, type_ptr: int) -> float:
    """Cells a standing defence covers against a ground attack; 0 if it cannot.

    rulesmd's ``GuardRange`` is absent from all six armed base defences and its
    own comment reads "def=use weapon range", so the reach is the weapon's own
    Range.  A Patriot declares ``AG=no`` -- it can only shoot aircraft -- and
    answers a ground push with nothing, which is why the table's flag decides
    instead of a name list.
    """
    row = _row_for(adapter, int(type_ptr))
    if row is None or not row.get("is_base_defense"):
        return 0.0
    if float(row.get("damage") or 0.0) <= 0.0:
        return 0.0
    if not row.get("ag", True):
        return 0.0
    return float(row.get("range") or 0.0)


def _pocket_values(adapter, rows):
    """Credits that answer an attack on each candidate.

    The pocket is what can actually shoot whoever attacks the target: mobile
    units within ``ASSAULT_CELLS``, plus only those structures that shoot -- a
    base defence whose weapon reaches the target cell.  The candidate's own
    cost is always counted; an unarmed structure beside the target adds
    nothing.

    Until 2026-10-24 every structure within ``STRUCTURE_CELLS`` was summed into
    every neighbour's pocket, so a dense Computer base priced as a single
    unbreakable blob and no building inside it ever cleared ``ATTACK_RATIO``:
    r28a's three arms ran ~6500 decisions with ``enemy_bld_hp`` monotonic
    (env2 3250 -> 19000) and zero structure hits.  Four refineries in a 2x2
    block are four 2000-credit prizes, not one 8000-credit defender; the same
    four inside a Tesla ring are a fortress, and the ring's own range is what
    says so.  Returns ``{slot: pocket}`` alongside the cheapest pocket, which
    is what the log reads as ``pocket_min``.
    """
    out = {}
    for slot, cell, _is_building, cost in rows:
        total = cost
        for other, ocell, o_building, o_cost in rows:
            if int(other) == int(slot):
                continue
            dist = ((cell[0] - ocell[0]) ** 2
                    + (cell[1] - ocell[1]) ** 2) ** 0.5
            if o_building:
                if POCKET_LEGACY:
                    if dist <= STRUCTURE_CELLS:
                        total += o_cost
                    continue
                reach = _defence_reach(
                    adapter, int(adapter._objects[int(other), 1]))
                if reach > 0.0 and dist <= reach + DEFENCE_REACH_MARGIN:
                    total += o_cost
            elif dist <= ASSAULT_CELLS:
                total += o_cost
        out[slot] = total
    return out, min(out.values()) if out else 0


# 2026-10-23 siege probe (temporary, HSJJ_SIEGE=1): the pocket test above
# deliberately refuses the enemy core until army_value clears 1.5x every
# defence that reaches the target, so bc5's teacher sat on 43-57 units while the
# Computer's yard grew from 11 to 39 structures and finished a nuclear silo
# (env1 step 2150: tgt=soviet_nuclear_missile_silo, enemy_bld_hp 27350 never
# fell).  This rule sends the same army straight at the yard, no pocket gate.
SIEGE = os.environ.get("HSJJ_SIEGE", "") not in ("", "0")
SIEGE_MIN_ARMY = int(os.environ.get("HSJJ_SIEGE_MIN", "24"))

# A base ring outranges a Grizzly, and a press that walks the army onto the
# structure walks it into that ring.  r61 (2026-10-26) env5 sent 20 units at the
# yard: the median closed to 20 cells and the army went 17 -> 6 in fifty
# decisions while `enemy_bld_hp` never fell and the yard stayed at hp 1000; env1
# and env7 pressed the same yard 5-6 times and also left it on 1000.  The table
# says what the army actually owns: Grizzly range 5.0, Mirage 7.0, a Tesla Coil
# 7.0 and a Pill Box 5.5, while the Prism Tank reaches 10.0 (rulesmd row [PRISM],
# cost 1200, prerequisite GAWEAP,GATECH).  env5 fielded two Prism Tanks at its
# best moment and env1/env2/env7 none, because `_first_item` buys the cheapest
# legal entry.
#
# So the siege army buys its own long-range vehicle, and once enough of the
# group out-ranges the ring the press names a ring cell inside our own reach
# instead of the structure.
SIEGE_TANK_TARGET = int(os.environ.get("RA2_SIEGE_TANK_TARGET", "6"))
SIEGE_STANDOFF_MIN_RANGE = float(
    os.environ.get("RA2_SIEGE_STANDOFF_RANGE", "9"))
SIEGE_STANDOFF_SHARE = float(os.environ.get("RA2_SIEGE_STANDOFF_SHARE", "0.25"))
# Units farther than this from the target are still marching, not fighting, and
# must not dilute the share.  r62 (2026-10-26) env2 fielded five Prism Tanks
# plus ten short-range units at the wall (0.33) while twenty more trailed 60
# cells behind, so the whole-map ratio never reached the old 0.4 and the
# standoff branch fired in zero of four arms (`presses(stand=0 ...)`).
SIEGE_NEAR_CELLS = float(os.environ.get("RA2_SIEGE_NEAR_CELLS", "24"))
# A strung-out column dies piecemeal at the ring.  Every r62 siege press read
# `dmin=9..21 dmed=23..74` -- the head already at the wall while the median was
# still 23-74 cells out -- and the enemy yard never lost a single hit point in
# four arms.  Above SIEGE_STAGE_AT cells the press names a staging cell on the
# SIEGE_STAGE_CELLS ring instead of the yard, so the column masses outside the
# ring before the first unit enters it.
SIEGE_STAGE_AT = float(os.environ.get("RA2_SIEGE_STAGE_AT", "18"))
SIEGE_STAGE_CELLS = float(os.environ.get("RA2_SIEGE_STAGE_CELLS", "16"))


def _enemy_yard(adapter) -> Optional[int]:
    # `enemies` comes from _enemy_targets, whose catalogue filter requires a
    # cost *and* a prerequisite.  A Construction Yard has no prerequisite, so
    # the one structure that ends the game was not in that list at all (env1
    # siege probe 2026-10-23 step 2600: tgt=war_miner while the yard stood).
    # The target_slot mask itself carries every discovered enemy object, so
    # scan that instead.
    for slot in adapter.target_slots:
        row = adapter._objects[slot]
        if not int(row[6]) & OBJECT_IS_BUILDING:
            continue
        if "construction yard" in _type_name(adapter, int(row[1])):
            return int(slot)
    return None


def _siege_tank_item(adapter) -> Optional[int]:
    """The long-range vehicle the siege army is short of, if it can be bought.

    Only the catalogue name is used -- the mask already answers prerequisites
    (GAWEAP + GATECH), cost and the queue, and the rulesmd row is what names the
    type.  Counted over the *combat* slots so a queued or limbo item does not
    count as fielded.
    """
    if not SIEGE:
        return None
    have = sum(1 for slot in _combat_slots(adapter)
               if "prism tank" in _type_name(adapter,
                                             int(adapter._objects[slot, 1])))
    if have >= SIEGE_TANK_TARGET:
        return None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) != int(QueueKind.VEHICLE):
            continue
        if "prism tank" in str(item.name).lower():
            return int(item_id)
    return None


def _ring_cell(adapter, target: tuple[int, int], radius: float,
               low: float, high: float,
               anchors: list[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """The passable, unoccupied cell in ``[low, high]`` cells of ``target``
    that sits closest to ``anchors`` (our own units)."""
    tx, ty = int(target[0]), int(target[1])
    blocked = adapter._blocked_building_cells()
    step = int(math.ceil(high)) + 1
    best = None
    for dy in range(-step, step + 1):
        for dx in range(-step, step + 1):
            dist = math.hypot(dx, dy)
            if dist < low or dist > high:
                continue
            cell = (tx + dx, ty + dy)
            if not adapter._cell_valid(cell) or cell in blocked:
                continue
            key = min((cell[0] - x) ** 2 + (cell[1] - y) ** 2
                      for x, y in anchors)
            if best is None or key < best[0]:
                best = (key, cell)
    return None if best is None else best[1]


def _standoff_cell(adapter, target_slot: int,
                   slots: list[int]) -> Optional[tuple[int, int]]:
    """A cell the army can shoot the structure from without entering its ring.

    Returns None unless a real share of the units *at the front*
    (``SIEGE_NEAR_CELLS`` of the target) out-ranges the ring; the units still
    marching do not count, and pressing a mostly short-range army to this ring
    would just park it out of its own reach.  Candidates lie on the circle
    ``range - 1.5`` around the structure, never inside it: a Prism Tank (10.0)
    stands 8.5-9.25 cells out while a Tesla Coil (7.0) and a Prism Cannon
    (8.0) cannot answer.
    """
    tx, ty = adapter._object_cell(target_slot)
    near = []
    for slot in slots:
        cell = adapter._object_cell(slot)
        if math.hypot(cell[0] - tx, cell[1] - ty) <= SIEGE_NEAR_CELLS:
            near.append((slot, cell))
    if not near:
        return None
    ranges = []
    for slot, _cell in near:
        row = _row_for(adapter, int(adapter._objects[slot, 1]))
        if row is None:
            continue
        ranges.append(max(float(row.get("range") or 0.0),
                          float(row.get("secondary_range") or 0.0)))
    far = [value for value in ranges if value >= SIEGE_STANDOFF_MIN_RANGE]
    if len(far) < max(3, SIEGE_STANDOFF_SHARE * len(near)):
        return None
    radius = max(far) - 1.5
    return _ring_cell(adapter, (tx, ty), radius, radius, radius + 0.75,
                      [cell for _slot, cell in near])


def _stage_cell(adapter, target_slot: int,
                slots: list[int]) -> Optional[tuple[int, int]]:
    """Where a strung-out column gathers before it enters the base ring."""
    cells = [adapter._object_cell(slot) for slot in slots]
    if not cells:
        return None
    return _ring_cell(adapter, adapter._object_cell(target_slot),
                      SIEGE_STAGE_CELLS, SIEGE_STAGE_CELLS - 0.75,
                      SIEGE_STAGE_CELLS + 0.75, cells)


def _strike_target(adapter, enemies, army_value: int,
                   pockets: dict) -> Optional[int]:
    """The locked strike, while it is still worth walking at.

    r29a (2026-10-24) measured the churn behind "why won't it attack": 134
    attack samples spread over 34 distinct targets, a median of two consecutive
    samples (16 decisions) on any one of them, while ``enemy_bld_hp`` stayed
    flat at 26250 / 25250 / 27400 across the three arms.  Every re-ranking
    issued a new attack-move far enough to be a march (dmed 32-41), so the army
    was turned around before it reached anything.  The lock outranks the
    priority list -- a harvester at tier 0 appearing mid-march no longer
    diverts the push -- and lets go when the target dies or leaves sight, when
    the army no longer beats what answers at it, or when the hold expires.
    """
    held = getattr(adapter, "_teacher_strike", None)
    if not held:
        return None
    until, pointer = int(held[0]), int(held[1])
    # Lock on the object pointer, not the row: the snapshot array is rebuilt
    # every observation and a slot can point at a different object once one
    # dies.  The pointer is the engine's own address and survives the rebuild.
    slot = next((int(s) for s in enemies
                 if int(adapter._objects[int(s), 0]) == pointer), None)
    if (_frame(adapter) >= until or slot is None
            or pointer in _unreachable(adapter)):
        try:
            adapter._teacher_strike = None
        except AttributeError:
            pass
        return None
    pocket = pockets.get(slot)
    if pocket is None or army_value < ATTACK_RATIO * pocket:
        try:
            adapter._teacher_strike = None
        except AttributeError:
            pass
        return None
    # r30a (2026-10-24): the lock held and the command landed, yet the army sat
    # at dmed 14 (dmin 4) for 150+ decisions while the target's hp never moved
    # and 25 units fell to 3.  Holding is only useful while the group is
    # closing; a target the group cannot path at is a hole the army is poured
    # into.  Track the best distance reached and the hp dealt, and let go once
    # neither has improved for UNREACHABLE_SAMPLES decisions.
    best = float(held[2]) if len(held) > 2 else _army_distance(adapter, slot)
    stalled = int(held[3]) if len(held) > 3 else 0
    hp = (float(held[4]) if len(held) > 4
          else float(adapter._objects[int(slot), 5]))
    now_dist = _army_distance(adapter, slot)
    now_hp = float(adapter._objects[int(slot), 5])
    if now_dist <= best - UNREACHABLE_MARGIN or now_hp <= hp - UNREACHABLE_DAMAGE:
        best, stalled, hp = min(best, now_dist), 0, now_hp
    else:
        stalled += 1
    if stalled >= UNREACHABLE_SAMPLES:
        try:
            adapter._teacher_strike = None
            blacklist = dict(getattr(adapter, "_teacher_unreachable", None) or {})
            blacklist[pointer] = _frame(adapter) + UNREACHABLE_FRAMES
            adapter._teacher_unreachable = blacklist
        except AttributeError:
            pass
        return None
    try:
        adapter._teacher_strike = (until, pointer, best, stalled, hp)
    except AttributeError:
        pass
    return slot


def _army_distance(adapter, slot: int) -> float:
    """Euclidean cells from the army's median cell to an object's cell."""
    cell = _army_cell(adapter)
    if cell is None:
        return float("inf")
    tx, ty = adapter._object_cell(int(slot))
    return float(((cell[0] - tx) ** 2 + (cell[1] - ty) ** 2) ** 0.5)


def _unreachable(adapter) -> dict:
    """Pointers blacklisted for UNREACHABLE_FRAMES, expired ones dropped."""
    now = _frame(adapter)
    blocked = dict(getattr(adapter, "_teacher_unreachable", None) or {})
    live = {p: f for p, f in blocked.items() if int(f) > now}
    if len(live) != len(blocked):
        try:
            adapter._teacher_unreachable = live
        except AttributeError:
            pass
    return live


def _attack_target(adapter, enemies, army_value: int) -> Optional[int]:
    """The best-priority target the army can beat *where that target stands*.

    target10 env3 (2026-10-22) already showed the shape: 32 units cleared the
    global 1.25x on the *field* enemy, attacked a ~22-unit force plus a standing
    base, and were 6 units by the next hundred decisions.  target22 env1 is the
    same event measured -- step 1000 ``army=29 atk_val=14600 def_val=8600
    atk_ok=1 committed=1``, step 1200 ``army=3 d_army_med=28``, 26 of 29 dead in
    200 decisions while ``enemy_bld_hp`` *rose* 17650 -> 18350 -- and the reason
    it repeats is that ``def_val`` counts only visible mobile units, so a gate on
    it is an order to charge a base.

    The pocket test is what "do not send everything" has to mean with this
    action space: ``ATTACK`` takes one group and one target, and ``GroupMode``
    cannot address a fraction of an army, so the split is made by *choosing a
    target whose defence is smaller than we are*.  What answers an attack is
    what can shoot it -- mobile units nearby and base defences whose own weapon
    reaches the target (``_defence_reach``), not every structure that shares a
    neighbourhood.  An isolated harvester or a refinery at the edge answers
    with a few hundred credits and passes; the same refinery inside a Tesla
    ring does not, and the army stays home where four Pill Boxes and its own
    guns cover the fight.

    A target also has to be worth the march.  360 rows of rulesmd declare
    ``Cost=0`` (``[AUTOMOBILE]``, light posts, ``[TRUCK]``, houses), and target23
    measured what that does to a pure "can we beat what answers" test:
    ``pocket_min=0`` in every arm from decision 300 on and ``strike`` high in
    153/159 samples -- the cheapest pocket on the map is always a worthless
    prop, so the test alone orders a 30-unit army across 38 cells of open
    ground to shoot at nothing (env3/env5: 77 attack presses, ``hp_drop`` 603
    and 45, both arms razed at home).  ``ATTACK_MIN_VALUE`` is the floor that
    makes the pocket test mean something: an attack has to take credits off the
    enemy's book.

    ``ATTACK_PRIZE_RATIO`` then prices the fight itself.  Beating a pocket is
    only worth doing when the prize inside it is a real fraction of what answers
    -- 52 units marched on ``war_miner:1400`` against a 14200 pocket because
    30000 cleared 1.5x of it, and came back with 10 units and no building
    damage.
    """
    rows = _pocket_rows(adapter, enemies)
    if not rows:
        return None
    pockets, _cheapest = _pocket_values(adapter, rows)
    held = _strike_target(adapter, enemies, army_value, pockets)
    if held is not None:
        return held
    army_cell = _army_cell(adapter)
    blocked = _unreachable(adapter)
    for slot, _cell, _b, cost in sorted(
            rows, key=lambda r: _attack_priority(adapter, r[0], army_cell)):
        if int(adapter._objects[int(slot), 0]) in blocked:
            continue
        if cost < ATTACK_MIN_VALUE:
            continue
        pocket = pockets[slot]
        if army_value < ATTACK_RATIO * pocket:
            continue
        if cost < ATTACK_PRIZE_RATIO * pocket:
            continue
        try:
            adapter._teacher_strike = (
                _frame(adapter) + STRIKE_HOLD_FRAMES,
                int(adapter._objects[int(slot), 0]),
                _army_distance(adapter, int(slot)), 0,
                float(adapter._objects[int(slot), 5]))
        except AttributeError:
            pass
        return int(slot)
    return None


def _frame(adapter) -> int:
    return int((adapter.snapshot or {}).get("frame", 0) or 0)


def _push_active(adapter) -> bool:
    return _frame(adapter) < int(getattr(adapter, "_teacher_push_until", 0) or 0)


def _start_push(adapter) -> None:
    try:
        adapter._teacher_push_until = _frame(adapter) + PUSH_HOLD_FRAMES
    except AttributeError:
        pass


def _decision_index(adapter) -> int:
    """Monotonic decision counter for the build/fight time slice."""
    n = int(getattr(adapter, "_teacher_decisions", 0) or 0) + 1
    try:
        adapter._teacher_decisions = n
    except AttributeError:
        pass
    return n


def _is_air_slot(adapter, slot: int) -> bool:
    """Whether an enemy object flies (row lookup by type, not by name)."""
    row = _row_for(adapter, int(adapter._objects[int(slot), 1]))
    return bool(row) and _is_air_row(row)


def _field_target(adapter, candidates) -> Optional[int]:
    """Hold one target for FIELD_HOLD_FRAMES so the group can actually kill it."""
    alive = {int(s) for s in candidates}
    if not alive:
        return None
    # Air first, nearest of them.  A Kirov over the base is the fastest way to
    # lose it and only the AA-capable units can answer it; r48 env1 kept
    # re-picking the nearest conscript while three airships levelled a dozen
    # structures.  Ground targets are ranked exactly as before when no air is
    # in the candidate list.
    air = [s for s in alive if _is_air_slot(adapter, s)]
    pool = air or alive
    if FIELD_HOLD_FRAMES <= 0:
        return int(min(sorted(pool),
                       key=lambda s: _enemy_distance_cells(adapter, s)))
    held = getattr(adapter, "_teacher_field", None)
    frame = _frame(adapter)
    if held is not None and frame < int(held[0]) and int(held[1]) in pool:
        return int(held[1])
    target = min(sorted(pool), key=lambda s: _enemy_distance_cells(adapter, s))
    try:
        adapter._teacher_field = (frame + FIELD_HOLD_FRAMES, target)
    except AttributeError:
        pass
    return int(target)


def _army_committed(adapter) -> bool:
    """Whether the field army is already out, past the base picket ring.

    target16 env1 ep1 (2026-10-22) re-decided this from scratch every decision:
    76 units reached a median of 41.7 cells from a base the enemy stood 35
    cells from, and then the last third of the match went 145 attack-raider to
    17 attack-visible -- the army was walked back to answer pickets at the
    16-cell ring while enemy_bld grew 32 -> 45 and the base lost 15 -> 6
    structures.  A median above COMMIT_CELLS means a push is on the field:
    picket-scale threats no longer recall it, and the value gate (which exists
    to decide whether to *leave*) no longer needs to reopen for it to keep
    pressing.  A real breach -- an enemy inside DEEP_THREAT_CELLS -- still
    pulls it home.

    ``_start_push`` also latches the decision for PUSH_HOLD_FRAMES, because the
    median only exceeds COMMIT_CELLS after the army has already survived the
    walk out.  target17 env2 (2026-10-22) never got that far: two episodes,
    zero attack-visible presses, 94 and 107 attack-raider presses, army 5-14
    cells from home while enemy_bld_hp climbed 13.9K -> 22.5K.
    """
    slots = _combat_slots(adapter)
    if len(slots) < 8 or adapter._base_cell is None:
        return False
    if _push_active(adapter):
        return True
    bx, by = adapter._base_cell
    cells = [adapter._object_cell(s) for s in slots]
    dists = sorted(((x - bx) ** 2 + (y - by) ** 2) ** 0.5 for x, y in cells)
    return dists[len(dists) // 2] > COMMIT_CELLS



# The idle branch re-issues SCOUT once every this many frames; one decision is
# about ten frames, so this is one press in four.  2026-10-23: the v2
# target_cell mask used to reject every SCOUT (bc4 316/316, P7 631/631) because
# the target is deliberately the farthest cell and therefore usually unexplored,
# so the collector stored neither SCOUT nor NOOP labels and the teacher's wait
# was silently replaced by the executor.  A move order persists once issued, so
# one press in four scouts exactly as far and spends the rest on the teacher's
# real wait action (`hold-no-target`), which is what gives BC a NOOP label.
SCOUT_REISSUE_FRAMES = 40
SCOUT_ISSUE_WINDOW = 10


def _first_passable_target(adapter) -> Optional[tuple[int, int]]:
    mask = adapter.mask
    xs = np.nonzero(mask["target_x"])[0]
    ys = np.nonzero(mask["target_y"])[0]
    if xs.size == 0 or ys.size == 0:
        return None
    # Prefer a point far from the own base to force scouting.
    base = adapter._base_cell or (0, 0)
    best = None
    best_d = -1
    for x in xs[::max(1, xs.size // 16)]:
        for y in ys[::max(1, ys.size // 16)]:
            cell = (int(x), int(y))
            if not adapter._cell_valid(cell):
                continue
            d = (cell[0] - base[0]) ** 2 + (cell[1] - base[1]) ** 2
            if d > best_d:
                best_d = d
                best = cell
    return best


def _passable_near(adapter, origin: tuple[int, int],
                   radius: int = 8) -> Optional[tuple[int, int]]:
    ox, oy = int(origin[0]), int(origin[1])
    for r in range(1, radius + 1):
        for dx in range(-r, r + 1):
            for dy in (-r, r):
                cell = (ox + dx, oy + dy)
                if adapter._cell_valid(cell):
                    return cell
        for dy in range(-r + 1, r):
            for dx in (-r, r):
                cell = (ox + dx, oy + dy)
                if adapter._cell_valid(cell):
                    return cell
    return None


def _guard_post(adapter, threats=None) -> Optional[tuple[int, int]]:
    """A passable cell between the yard and the incoming wave.

    DEFEND used to target the yard's own cell, so the army stood on the
    Construction Yard while the Computer ate refineries off the flanks
    (target10 env5, 2026-10-22).  Without a threat the nearest passable cell to
    the yard is kept, so a call site that only needs "home" is unchanged.
    """
    base = adapter._base_cell
    if base is None:
        return None
    bx, by = float(base[0]), float(base[1])
    pts = [adapter._object_cell(int(s)) for s in (threats or [])]
    if pts:
        tx = sum(float(p[0]) for p in pts) / len(pts)
        ty = sum(float(p[1]) for p in pts) / len(pts)
        dx, dy = tx - bx, ty - by
        norm = math.hypot(dx, dy)
        if norm > 1e-6:
            dx, dy = dx / norm, dy / norm
            for step in (GUARD_POST_CELLS, GUARD_POST_CELLS - 1.5,
                         GUARD_POST_CELLS + 1.5):
                cell = (int(round(bx + dx * step)),
                        int(round(by + dy * step)))
                if adapter._cell_valid(cell):
                    return cell
    return _passable_near(adapter, base)


def _post_cell(adapter, index: int) -> Optional[tuple[int, int]]:
    """The `index`-th ring post around the yard: 8 arcs, then a second ring."""
    base = adapter._base_cell
    if base is None:
        return None
    radius = GUARD_POST_CELLS + GUARD_POST_STRIDE * (index // GUARD_POSTS)
    angle = 2.0 * math.pi * ((index % GUARD_POSTS) / float(GUARD_POSTS)) + 0.6
    cell = (int(round(base[0] + radius * math.cos(angle))),
            int(round(base[1] + radius * math.sin(angle))))
    if adapter._cell_valid(cell):
        return cell
    return _passable_near(adapter, cell, radius=3)


def _home_spread(adapter) -> Optional[tuple[int, tuple[int, int]]]:
    """One idle unit that should move to its home post, or None.

    Only units already within `GUARD_HOME_CELLS` of the yard are considered, so
    a group that is marching is never dragged back.  Returns (slot, cell).
    """
    base = adapter._base_cell
    if base is None:
        return None
    frame = int((adapter.snapshot or {}).get("frame", 0) or 0)
    sent = _repair_cooldown(adapter, "_teacher_guard_sent")
    last = getattr(adapter, "_teacher_guard_last", None)
    if last is not None and frame - int(last) < GUARD_SPREAD_INTERVAL:
        return None
    for index, slot in enumerate(_combat_slots(adapter)):
        cx, cy = adapter._object_cell(int(slot))
        if math.hypot(cx - base[0], cy - base[1]) > GUARD_HOME_CELLS:
            continue
        cell = _post_cell(adapter, index)
        if cell is None:
            continue
        if math.hypot(cx - cell[0], cy - cell[1]) <= GUARD_POST_SLACK:
            continue
        ptr = int(adapter._objects[slot, 0])
        if frame - int(sent.get(ptr, -GUARD_SPREAD_REISSUE)) < \
                GUARD_SPREAD_REISSUE:
            continue
        sent[ptr] = frame
        try:
            adapter._teacher_guard_last = frame
        except AttributeError:
            pass
        return int(slot), cell
    return None


def _is_miner_type(adapter, type_ptr: int) -> bool:
    for item in adapter.items.values():
        if int(item.pointer_self) == int(type_ptr):
            return "Miner" in item.name or "miner" in item.name
    return False


def _is_infantry(adapter, slot: int) -> bool:
    return int(adapter._kind_for_type(
        int(adapter._objects[slot, 1]))) == int(QueueKind.INFANTRY)


def _deploy_posture_press(adapter, mask, base_threat, may_attack,
                          committed) -> Optional[int]:
    """Soldier slot to dig in, or None.  Only while the enemy is on the base.

    Called only when DEPLOY_POSTURE is on.  `mobile_slots` already excludes
    deployed objects, so `ready` is exactly the standing deployable infantry;
    keeping one of them mobile is the guard against the 2026-10-22 freeze where
    every soldier went down and GroupMode.ALL had nobody left to walk.
    """
    if not DEPLOY_POSTURE or not base_threat:
        return None
    if may_attack or committed:
        return None
    if int(getattr(adapter, "_teacher_down_streak", 0)) >= DEPLOY_MAX_HOLD:
        return None
    if not adapter.deploy_settled:
        return None
    ready = [int(s) for s in adapter.mobile_slots
             if _is_infantry(adapter, s) and s in adapter.deploy_slots]
    if len(ready) < 2:
        return None
    if not mask["mode"][int(CommandMode.DEPLOY)] or \
            not mask["group"][int(GroupMode.SLOT)]:
        return None
    slot = ready[0]
    return slot if mask["unit_slot"][slot] else None


def _combat_slots(adapter) -> list[int]:
    """Mobile units that are neither harvesters nor picket dogs.

    A dog in the assault group is a dog thrown away: zero damage to every
    vehicle and structure armour, so it neither kills nor soaks anything the
    attack needs.
    """
    return [int(s) for s in adapter.mobile_slots
            if not _is_miner_type(adapter, int(adapter._objects[s, 1]))
            and not _is_dog_type(adapter, int(adapter._objects[s, 1]))]


def _army_size(adapter) -> int:
    """Own units the commander can still act on, deployed ones included.

    ``mobile_slots`` drops a soldier the moment it sits down, so an army-size
    gate read from it alone treats a squad that just deployed as a disbanded
    one and sends the commander back to production.
    """
    return len(adapter.mobile_slots) + len(adapter.deployed_slots)


@lru_cache(maxsize=1)
def _harvester_capacity() -> dict[str, float]:
    """rulesmd ``Storage`` per harvester name (War Miner -> 40).

    The native cargo register counts ore units, so a load only means
    "nearly full" against the vehicle's own hold.
    """
    path = Path(__file__).with_name("tensor_rules.full.json")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                         # noqa: BLE001
        return {}
    if isinstance(rows, dict):
        rows = rows.get("types", [])
    table: dict[str, float] = {}
    for row in rows:
        if not row.get("harvester"):
            continue
        # The extractor lists a type once per house, and a duplicate row can
        # carry no Storage field, so the largest hold wins.
        name = str(row.get("display_name", ""))
        table[name] = max(table.get(name, 0.0),
                          float(row.get("storage") or 0.0))
    return table


def _miner_capacity(adapter, type_ptr: int) -> float:
    for item in adapter.items.values():
        if int(item.pointer_self) == int(type_ptr):
            return float(_harvester_capacity().get(item.name, 0.0))
    return 0.0


@lru_cache(maxsize=1)
def _combat_table() -> dict[str, dict]:
    """rulesmd weapon numbers per type name, for purchase ordering.

    The catalog carries cost and prerequisites and nothing about what a unit
    actually does, so "cheapest legal infantry" bought a dog army and `WEEDGUY`:
    rulesmd's own comment above that paragraph reads "Hack to make MultiMissile
    work! Don't change data!", its ``Primary=NukeCarrier`` declares no Damage,
    and the extractor records ``damage=0 cooldown=0 range=0`` -- yet it costs 300
    and passes the prerequisite filter.  guard1 env2 pressed it 30 times out of
    303 labels while the AI armour walked into the base.
    """
    path = Path(__file__).with_name("tensor_rules.full.json")
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except Exception:                         # noqa: BLE001
        return {}
    if isinstance(rows, dict):
        rows = rows.get("types", [])
    table: dict[str, dict] = {}
    for row in rows:
        name = str(row.get("display_name", ""))
        if not name:
            continue
        # One type can be listed per house; the row that shoots hardest wins.
        old = table.get(name)
        if old is None or float(row.get("damage") or 0.0) > float(
                old.get("damage") or 0.0):
            table[name] = row
    return table


@lru_cache(maxsize=1)
def _combat_table_lower() -> dict[str, dict]:
    """``_combat_table`` keyed by the lower-case name ``_type_name`` returns."""
    return {name.lower(): row for name, row in _combat_table().items()}


def _row_for(adapter, type_ptr: int) -> Optional[dict]:
    """The rulesmd row for a live object's type, or None if the table misses it."""
    name = _type_name(adapter, int(type_ptr))
    return _combat_table_lower().get(name) if name else None


# rulesmd's rotor and fixed-wing locomotors: the only field that marks a type
# as flying.  QueueKind.AIRCRAFT is not enough, because the BlackHawk is a
# VehicleType built from the War Factory -- [SHAD] shares the rotor GUID below
# with the Hind and the Kirov, and target18 (2026-10-22) still bought 3-26 per
# episode through that hole (22-43 presses in the target16 arms, 22k-43k
# credits, zero enemy structures destroyed in any episode).
AIR_LOCOMOTORS = frozenset({
    "{92612C46-F71F-11D1-AC9F-006008055BB5}",  # rotor
    "{4A582746-9839-11D1-B709-00A024DDAFD1}",  # fixed wing
})


def _is_air_item(item) -> bool:
    if int(item.kind) == int(QueueKind.AIRCRAFT):
        return True
    row = _combat_table().get(str(item.name))
    return bool(row) and str(row.get("locomotor", "")) in AIR_LOCOMOTORS


# Water-only types.  Aegis Cruiser is `Category=AFV` like a tank and only
# `MovementZone=Water` separates it, which is why the round-27 AA picker ranked
# it behind the IFV on the AA column and the mask offered it on any map with
# water.  A ground army cannot use it, so it stays out of every purchase list.
NAVAL_ZONES = ("water", "naval")


def _is_naval_item(item) -> bool:
    row = _combat_table().get(str(item.name))
    if not row:
        return False
    return ("water" in str(row.get("movementzone", "")).lower()
            or "naval" in str(row.get("category", "")).lower())


# A recon flyover is not the Kirov moment.  [SPYP] Soviet Spy Plane crosses the
# map at ~step 600 with a 6-damage gun and used to latch the AA rule for the
# rest of the match: round25 (2026-10-24) bought four Patriots by step 700-950
# in all four arms while the first Kirov appeared at 1100-3250.  Every real
# attacker (Kirov 250, Rocketeer 25, Hornet 40, MIG 750) clears this floor.
AIR_THREAT_DAMAGE = 20.0


def _air_threat(item) -> bool:
    if not _is_air_item(item):
        return False
    row = _combat_table().get(str(item.name))
    if row is None:
        return True
    return float(row.get("damage") or 0.0) >= AIR_THREAT_DAMAGE


def _air_seen(adapter) -> bool:
    """Latch: the enemy has shown an air unit at least once this match.

    A Kirov is produced for the rest of the match once the Computer has its
    Battle Lab, and the one that matters reaches the base before a reactively
    built Patriot finishes, so the latch -- not the current frame's visible
    set -- is what the AA target is keyed on.
    """
    if getattr(adapter, "_teacher_air_seen", False):
        return True
    types = {int(item.pointer_self): _air_threat(item)
             for item in adapter.items.values()}
    objects = adapter._objects
    for slot in adapter.target_slots:
        if types.get(int(objects[slot, 1])):
            try:
                adapter._teacher_air_seen = True
            except AttributeError:
                pass
            return True
    return False


def _is_aa_type(adapter, type_ptr: int) -> bool:
    """Air capability from the projectile, not from the name.

    rulesmd puts the gate on the projectile: ``[AAHeatSeeker] AA=yes AG=no``
    (Patriot, air only) and ``[FlakProj]`` the same, while every ground gun
    (Pill Box, Prism, Sentry, Tesla) carries no ``AA`` at all.  The extractor
    now records that as ``aa``/``ag`` per type.  The name list is only the
    fallback for rows that predate the field.
    """
    if not DEFENSE_TABLE:
        name = _type_name(adapter, int(type_ptr))
        return any(needle in name for needle in AA_NAMES)
    row = _row_for(adapter, type_ptr)
    if row is not None and "aa" in row:
        return bool(row.get("aa"))
    name = _type_name(adapter, int(type_ptr))
    return any(needle in name for needle in AA_NAMES)


def _is_air_row(row: dict) -> bool:
    return (str(row.get("locomotor", "")) in AIR_LOCOMOTORS or
            int(row.get("kind", -1)) == int(QueueKind.AIRCRAFT))


def _cover_ring(adapter, air: bool = False) -> float:
    """The farthest reach of the static guns that can answer this threat.

    rulesmd's ``GuardRange`` is absent from all six armed base defenses and its
    own comment says "def=use weapon range", so a standing Pill Box covers 5.5
    cells, a Prism 8, a Patriot 12 -- and the Patriot only against aircraft
    (``AG=no``).  A flat 16-cell ring was simultaneously too generous for the
    Pill Box and blind to which structure owns the reach.
    """
    if not DEFENSE_TABLE:
        return 0.0
    best = 0.0
    for slot in adapter.own_building_slots:
        row = _row_for(adapter, int(adapter._objects[slot, 1]))
        if row is None or not row.get("is_base_defense"):
            continue
        if float(row.get("damage") or 0.0) <= 0.0:
            continue
        if air and not row.get("aa"):
            continue
        if not air and not row.get("ag", True):
            continue
        best = max(best, float(row.get("range") or 0.0))
    return best


def _aa_count(adapter) -> int:
    return sum(1 for slot in adapter.own_building_slots
               if _is_aa_type(adapter, int(adapter._objects[slot, 1])))


def _row_hits_air(row) -> Optional[bool]:
    """Table answer to "can this type shoot aircraft", None without a row.

    `aa` is the primary projectile's flag, `secondary_aa` the second slot's:
    Guardian GI's M60 cannot (aa=False) while its MissileLauncher can, so a
    primary-only read is what kept the mobile AA layer on a name whitelist.

    The flag alone is not capability.  ``[DOG] Secondary=VirtualScanner`` and
    ``[ENGINEER] DefuseKit`` are AA=yes with 0/1 damage, so a flag-only read
    both bought them as AA and counted them in ``aamob`` (round27b's "7 AA
    mobiles" included dogs).  The damage floor is 10, the same line the role
    table draws; the control arm keeps the old read through the switch.
    """
    if not row:
        return None
    hits = bool(row.get("aa_any", row.get("aa"))) or bool(
        row.get("secondary_aa"))
    if not hits:
        return False
    return _aa_weapon_damage(row) >= AA_DAMAGE_FLOOR


def _aa_weapon_damage(row) -> float:
    if not row:
        return 0.0
    if bool(row.get("secondary_aa")):
        return float(row.get("secondary_damage") or 0.0)
    return float(row.get("damage") or 0.0)


def _aa_mobile_count(adapter) -> int:
    out = 0
    for slot in adapter._mobile_slots:
        type_ptr = int(adapter._objects[slot, 1])
        row = _row_for(adapter, type_ptr)
        # A helicopter or a warship with an AA gun is not the mobile AA layer:
        # env5 finished r27b with ``aamob=3`` being two BlackHawks and one IFV.
        if AA_FILTER and row is not None and (
                str(row.get("locomotor", "")) in AIR_LOCOMOTORS
                or any(zone in str(row.get("movementzone", "")).lower()
                       for zone in NAVAL_ZONES)
                or "naval" in str(row.get("category", "")).lower()):
            continue
        hits = _row_hits_air(row)
        if hits is None:
            name = _type_name(adapter, type_ptr)
            hits = any(needle in name for needle in AA_MOBILE_NAMES)
        if hits:
            out += 1
    return out


def _first_aa_mobile(adapter, bank: int) -> Optional[int]:
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) == int(QueueKind.BUILDING):
            continue
        if _is_air_item(item) or _is_naval_item(item):
            continue
        row = _row_for(adapter, int(item.pointer_self))
        hits = _row_hits_air(row)
        if hits is None:
            name = str(item.name).lower()
            hits = any(needle in name for needle in AA_MOBILE_NAMES)
        if not hits:
            continue
        if int(item.cost) > bank or adapter._already_producing(item):
            continue
        cost = max(int(item.cost), 1)
        key = (-_aa_weapon_damage(row) / cost, cost, int(item_id))
        if best is None or key < best[0]:
            best = (key, int(item_id))
    return None if best is None else best[1]



# rulesmd armour columns are indexed by ``armor_id`` (0 none ... 5 heavy ... 8
# concrete), and the multipliers are decisive: Attack Dog's ``Verses`` are
# ``1,1,1,0,0,0,...`` -- literally zero damage against light, medium, heavy, wood,
# steel and concrete -- while GI does 0.25 against heavy.  With nothing on sensor
# the army is bought for the threat that actually killed every long game so far.
ANTI_ARMOR_FALLBACK = 5
# Any vehicle armour at or above heavy in the sample retargets the whole
# purchase list at heavy, whatever the modal armour is.  target14 env1 ep1
# (2026-10-22) mixed two dozen conscripts with the armour wave and the modal
# rule kept buying GI -- 2.5 dps against heavy, 39 GIs lost 21 for about two
# kills at step 550 -- while a Grizzly does 15.3 on the same column.  One
# visible Rhino is enough: the army exists to answer the heaviest thing the
# Computer fields, and infantry is what our structures' own guns are for.
HEAVY_ARMOR = 4

# Saving the bank for armour is a stronger commitment than retargeting a
# weapon, and medium (4) is an enemy War Miner.  Holding 700 credits of
# infantry production for a miner nobody has to shoot is how an economy
# stalls; only the true heavy column (5: Rhino/Grizzly/Apocalypse) does.
HEAVY_SEEN_ARMOR = 5

# Effective DPS a purchase needs before the bank is worth holding for it.
# Against heavy armour the Allied catalog offers Grizzly 15.4 at 700 credits,
# while GI / Guardian GI / IFV sit at 2.5-2.6; 8 is the middle of that gap.
HEAVY_MIN_DPS = 8.0

# A purchase has to be able to hurt what is standing on the base.  rulesmd gives
# the support types their real numbers -- `Engineer` / `Soviet Engineer` / `Yuri
# Engineer` are damage=1 cooldown=2, `Psi-Corp Trooper` damage=1 cooldown=20 --
# and they sit at 0.56 and 0.08 effective DPS while the cheapest soldier the
# barracks sells (GI, 15/2) sits at 10.  This is a floor, not a ranking: place1
# env1 bought 64 engineers out of 171 reinvest labels under the earlier relative
# bar, because a bar measured against the best item in the yard is raised by the
# one 400-damage type that happens to be legal and then excludes the tanks too.
MIN_PURCHASE_DPS = 2.0

# Feed both production lines.  Off only for the A/B control arm (queue-parallel1).
PREFER_IDLE_QUEUE = os.environ.get("RA2_QUEUE_PARALLEL", "1") != "0"


# The Attack Dog is a picket, not a soldier.  rulesmd gives it ``Verses`` 0
# against every vehicle and structure armour, so its 30/3 -- the best raw DPS
# a 200-credit infantry-bay unit has -- only ever lands on infantry.  Scoring
# by the armour actually fielded made it the top purchase whenever the AI
# walked conscripts in: target8 env1 pressed ten dogs in forty decisions at a
# 10K bank and the eight-episode batch never scratched a structure.  User
# ruling 2026-10-22: fast, so two early dogs scout the map and answer an
# engineer walking into the base, and that is the whole job.
DOG_CAP = 2
DOG_EARLY_FRAME = 25000

# Structure armour columns: Wood 6, Steel 7, Concrete 8.  A purchase that does
# nothing to any of them cannot end a base race, whatever it does to infantry.
STRUCTURE_ARMORS = (6, 7, 8)


def _is_dog_type(adapter, type_ptr: int) -> bool:
    for item in adapter.items.values():
        if int(item.pointer_self) == int(type_ptr):
            return "attack dog" in str(item.name).lower()
    return False


def _dog_count(adapter) -> int:
    """Own attack dogs standing on the map, on whatever mission."""
    objects = adapter._objects
    if objects is None or not objects.size:
        return 0
    own = int(adapter._own_house)
    return sum(1 for slot in range(len(objects))
               if int(objects[slot, 2]) == own
               and int(objects[slot, 6]) & 1
               and _is_dog_type(adapter, int(objects[slot, 1])))


def _first_dog(adapter) -> Optional[int]:
    """The picket dog, while the match is still young and fewer than two stand.

    ``DOG_EARLY_FRAME`` is the "前期" half of the user's rule: the scripted
    opening finishes near frame 4300 and a 6000-decision match runs past 100k,
    so this window is roughly the first several hundred decisions.  Both the
    live count and the presses are capped at two: target9 pressed 181-247 dogs
    per episode without one ever leaving the factory queue, because a refused
    press leaves nothing to count and the produce probe blamed the concurrent
    spend, not the button.
    """
    if _dog_count(adapter) >= DOG_CAP:
        return None
    if int(getattr(adapter, "dog_presses", 0)) >= DOG_PRESS_CAP:
        return None
    if int(adapter.snapshot.get("frame", 0)) > DOG_EARLY_FRAME:
        return None
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or not _is_dog_type(adapter, int(item.pointer_self)):
            continue
        if adapter._already_producing(item):
            continue
        if best is None or int(item.cost) < best[0]:
            best = (int(item.cost), int(item_id))
    return None if best is None else best[1]


def _enemy_armor(adapter) -> int:
    """The armour class of the enemy force we actually have to fight.

    Counting the whole map read the AI's conscript levy as "infantry" at the
    moment its armour was standing on our buildings, so the purchase order kept
    buying dogs -- rulesmd gives a dog ``Verses`` 0 against every vehicle armour,
    i.e. a unit that cannot answer the raid.  The threat ring is the sample when
    anything is in it; the open field only answers when nothing is.
    """
    name_of = {int(item.pointer_self): str(item.name)
               for item in adapter.items.values()}
    table = _combat_table()
    targets = _enemy_targets(adapter)
    near = [slot for slot in targets
            if _enemy_distance_cells(adapter, slot) <= BASE_THREAT_CELLS]
    counts: dict[int, int] = {}
    for slot in (near or targets):
        type_ptr = int(adapter._objects[slot, 1])
        if int(adapter._kind_for_type(type_ptr)) == int(QueueKind.BUILDING):
            continue
        row = table.get(name_of.get(type_ptr, ""))
        if row is None:
            continue
        armor = int(row.get("armor_id", -1))
        if armor < 0:
            continue
        counts[armor] = counts.get(armor, 0) + 1
    if not counts:
        return ANTI_ARMOR_FALLBACK
    heavy = [armor for armor in counts if armor >= HEAVY_ARMOR]
    if heavy:
        return max(heavy)
    return max(counts, key=lambda armor: (counts[armor], -armor))


def _enemy_heavy_seen(adapter) -> bool:
    """Whether a true heavy-armour mobile is on the board.

    ``_enemy_armor`` counts medium (an enemy War Miner) as heavy enough to
    retarget, see HEAVY_ARMOR; holding the bank is a different question and
    reads the heavy column alone.
    """
    name_of = {int(item.pointer_self): str(item.name)
               for item in adapter.items.values()}
    table = _combat_table()
    for slot in _enemy_targets(adapter):
        type_ptr = int(adapter._objects[slot, 1])
        if int(adapter._kind_for_type(type_ptr)) == int(QueueKind.BUILDING):
            continue
        row = table.get(name_of.get(type_ptr, ""))
        if row is not None and \
                int(row.get("armor_id", -1)) >= HEAVY_SEEN_ARMOR:
            return True
    return False


def _weapon_score(row: dict, armor: int) -> float:
    """Effective damage per second of one weapon row against one armour class.

    A negative score means the paragraph has no weapon at all.
    """
    damage = float(row.get("damage") or 0.0)
    cooldown = float(row.get("cooldown") or 0.0)
    if damage <= 0.0 or cooldown <= 0.0:
        return -1.0
    verses = row.get("verses") or []
    mult = float(verses[armor]) if 0 <= armor < len(verses) else 1.0
    reach = min(float(row.get("range") or 0.0), 12.0) / 12.0
    return damage / cooldown * mult * (1.0 + reach)


def _combat_score(adapter, item, enemy_armor: int) -> Optional[float]:
    """Effective damage per second of one purchase against ``enemy_armor``.

    ``None`` means the extractor has no row for this name -- the caller falls
    back to price order rather than letting an unknown type block production.
    Zero is reachable and means "shoots, but not at this armour".
    """
    row = _combat_table().get(str(item.name))
    if row is None:
        return None
    return _weapon_score(row, enemy_armor)


def _unbuildable(item) -> bool:
    """True when rulesmd says the type can never leave a factory.

    Two shapes, both live mask bits in the engine's own sidebar list.  A
    negative ``TechLevel`` is the obvious one (Howitzer).  The other is stolen
    tech: ``RequiresStolenSovietTech``/``RequiresStolenAlliedTech`` units only
    appear after the enemy's tech building is captured, but the mask only reads
    prerequisites and cost, so ``Chrono Ivan`` -- 1750 credits, TechLevel 9 --
    looked buildable to an Allied player and was pressed 401 times in target11
    env5 (343 in env1, 279 in env3) for zero deliveries.  Those presses also
    held ``_pending_press``, which blocks every expansion order behind them.
    """
    row = _combat_table().get(str(item.name))
    if row is None:
        return False
    level = row.get("tech_level")
    if level is not None and float(level) < MIN_TECH_LEVEL:
        return True
    return bool(row.get("requires_stolen_soviet_tech") or
                row.get("requires_stolen_allied_tech"))


def _structure_score(adapter, item) -> Optional[float]:
    """Best effective DPS this purchase has against any structure armour.

    ``None`` keeps the unknown-name fallback.  Tanya/SEAL are the known false
    negatives (their anti-building power is C4, not a weapon row) and neither
    is reachable without a Battle Lab this teacher never builds.
    """
    row = _combat_table().get(str(item.name))
    if row is None:
        return None
    return max(_weapon_score(row, armor) for armor in STRUCTURE_ARMORS)


# What a unit with no extractor row counts as in a force comparison.  The table
# covers every buildable rulesmd type, so this is a guard for odd contacts, not
# a price list; 200 is the cheapest soldier (GI), which keeps an unknown enemy
# from inflating the attack bar.
FALLBACK_UNIT_VALUE = 200


def _force_value(adapter, slots) -> int:
    """Credits standing in ``slots`` -- how armies are compared, not heads.

    A GI and a Rhino are one unit each and 200 vs 900 credits: target14 env3
    ep1 (2026-10-22) held 79 units against ~40 mobile and the 1.97 headcount
    ratio sat just under ``ATTACK_RATIO``, so the army never left home while
    the Computer grew to 43 structures and 30K hit points.  The same 2.0 ratio
    on value would have sent it long before.
    """
    name_of = {int(item.pointer_self): str(item.name)
               for item in adapter.items.values()}
    table = _combat_table()
    total = 0
    for slot in slots:
        row = table.get(name_of.get(int(adapter._objects[slot, 1]), ""))
        cost = row.get("cost") if row else None
        total += int(cost) if cost else FALLBACK_UNIT_VALUE
    return total


LOADED_FRACTION = 0.5

# Income has to become an army, or it is not an economy: with the RETURN branch
# removed the teacher ended a match holding 10200 credits while its base was
# being razed, because the only production rule was gated on `army < 3` and the
# scripted opening leaves 12-30 units standing.  A credit reserve keeps the rule
# self-clearing -- each order spends 200-1000, and harvest income is a few
# credits per decision -- so reinvesting costs tens of decisions, not hundreds.
INVEST_RESERVE = 2000
ARMY_CAP = 60

# The cap holds income *below* this bank, and nothing above it.  long6k_fix3 env1
# (decision 700 -> 1750, 1050 decisions) sat on exactly 65 mobile units with
# `ready` pinned at 47 while credits climbed 1900 -> 8400, because `army <
# ARMY_CAP` was false and no rule could spend the surplus; the AI used the same
# window to take the Construction Yard at 700 and the War Factory at 1750, and a
# razed yard is not rebuildable.  Above this bank the army cap stops being a
# spending limit and the queue keeps buying.
SPEND_SURPLUS = 6000

# Buying only the cheapest infantry is what made a 30-unit army: mob1 env2 stood
# at 30 units from decision 200 to 900 with the bank climbing 12700 -> 16700, and
# the AI razed five buildings in the following 200 decisions.  Above this bank the
# queue starts taking vehicles, so saved money buys armour instead of dogs.
# It has to sit above INVEST_RESERVE: the reinvest rule only fires from that
# reserve, so a tier below it would mean the opening never buys infantry at all.
VEHICLE_TIER = 3000

# Income buys income first.  The 2026-10-22 miner probe (env127, dry_heat) bought
# one Chrono Miner and sent it no order at all: it was born on mission 5 at the
# factory exit, stood on mission 10 (harvest) 50 decisions later, filled 0 -> 19,
# sold, filled again -- and the bank turned upward after the 1400 purchase.  One
# harvester earns ~1.8 credits per decision, which cannot pay for an army *and* a
# rebuilt base, and every long game so far lost with exactly one miner standing
# (long6k_fix3 env1/env2 both died at `miners=[70]`).  This is not the miner iron
# rule being relaxed: buying is not ordering, and `_select_units` still drops
# every harvester out of every group.  The cap is per standing refinery pair now:
# target10 env5 held four miners on two refineries and was the only episode that
# still had an economy at step 1650.
MINER_CAP = int(os.environ.get("RA2_MINER_CAP", "4"))
# Two of each production building, three refineries.  This is the shape every
# Allied opening guide converges on -- one refinery next to the ore, then the
# war factory, then two more refineries before anything else -- and it is also
# what rulesmd tells its own AI to do (`HarvestersPerRefinery=2,2,1`,
# `AIExtraRefineries=2,1,0`).  The order that produced it is not this dict's
# order any more: `_scale_item` picks the role whose standing/target ratio is
# lowest, which walks power -> refinery -> factory -> refinery -> power ->
# factory -> refinery instead of finishing all five refineries behind a factory
# that never gets built (fac1 2026-10-24: `wf=1` in all four arms).
SCALE_TARGETS = {-1: SCALE_TARGET,
                 -6: 3,
                 -2: int(os.environ.get("RA2_FACTORY_TARGET", "2"))}
# Off by default so the control arm reproduces fac1 exactly.
REF_FOLLOWS_MINERS = os.environ.get("RA2_REF_FOLLOWS_MINERS", "0") == "1"
# The factory target is a floor, not a ceiling.  r27b env3 held 11K -> 18.8K
# from step 1400 to 1600 with ``fac=1 busy=1 queued=1`` -- one producing row,
# one order in it -- while the standing army grew by two units.  The bank was
# not short of money, the single vehicle line was short of time.  With this on,
# a fat bank plus a busy vehicle queue raises the target to FACTORY_MAX, so
# `_scale_item` is allowed to ask for the second (third, fourth) factory; the
# ratio ordering still puts it behind whatever is thinner.
FACTORY_DYNAMIC = os.environ.get("RA2_FACTORY_DYNAMIC", "0") == "1"
FACTORY_MAX = int(os.environ.get("RA2_FACTORY_MAX", "4"))
FACTORY_BANK = int(os.environ.get("RA2_FACTORY_BANK", "6000"))
# A miner is kept only while this much survives it.  The old floor was
# INVEST_RESERVE, which with the continuous production rule below meant the bank
# never reached 3400 and the second miner was never bought.
MINER_RESERVE = 1000

# Production floor.  `produce-reinvest` used to fire only from INVEST_RESERVE,
# and target10 (2026-10-22) starved inside it: env1 ran decisions 1400-1450 at
# money 1270-1911 with `teacher=SCOUT exec=NOOP`, env5 the same at 825-1289, and
# both armies sat still while the Computer built 30+ structures.  The mask already
# nets out the orders the factories have not been paid for yet (see
# NativeCommanderAdapter._production_backlog), so the bank below the reserve is
# spendable money, not a rebuild fund the teacher has to hoard.
PRODUCE_FLOOR = 400

# How much cash a structure expansion has to leave behind.  The global
# SPEND_SURPLUS gate it replaces kept the second refinery legal at 6000 credits
# and unbuilt at 5999: env3 stood two War Factories and one refinery from step
# 400 to its death.
SCALE_RESERVE = 400

# Tactical gates, both added after the economy worked.  `defend-base` used to
# require mobile_slots < 8, which made it unreachable in every match the fixed
# teacher played (15-49 units standing), and `attack-visible-target` fired on
# two: the army trickled toward the nearest contact, the AI walked into the
# unguarded base, and the match ended with loaded miners and no refinery.
# 16, not 10: target13 env1 ep2 (2026-10-22) met the wave at step 300 with 31
# units standing on the base, killed it, then read 45.3 cells of clear space and
# sent the whole army at the enemy base -- the next wave walked in behind them
# and razed the yard at 550 while the army was 35 cells out.  A ring that only
# reacts at 10 cells is inside the enemy's firing line, not outside it.
BASE_THREAT_CELLS = 16.0
# Air is on a different clock.  r48 env1 (2026-10-25) lost 12 structures and all
# nine defenses between steps 1600 and 1800 to three Kirovs while the six mobile
# AA units stayed inside the 16-cell ground ring: the airships were already
# visible at 37-40 cells at step 1400 (``foe=kirov_airship:3``) and a Kirov
# crosses ~35 cells in 200 decisions, so the chase has to start outside the
# ground ring.  Only air uses this radius -- ground pickets keep the 16-cell
# rule -- and the units it pulls are the ones that can answer air.
AIR_THREAT_CELLS = float(os.environ.get("RA2_AIR_THREAT_CELLS", "30"))
# target9 (2026-10-22) showed 12 is a donation, not a mass.  env1 grew 14 -> 23
# by step 400, pressed ATTACK because 23 >= 12, and held 11 by step 500; at 900
# the Computer's wave met 15 defenders, took the War Factory and the yard, and
# the match ended at 1513 with legal=0 and 7700 credits.  The bar is now parity
# against the visible mobile enemy, and since target14 it is measured in
# credits of units standing, not heads: 6000 is 30 GIs or 8.5 Grizzlies.
ATTACK_VALUE = 6000
# target10 env3 (2026-10-22) cleared 1.25x: 32 units attacked a ~22-unit field
# and a standing base at step 550, were down to 6 by 650, and the Computer's
# wave then took the base apart.  A raid needs a real edge, not parity; the
# defence rule below still answers anything that walks into the ring.  1.5 on
# credits rather than 2.0 on heads: target14 env3 ep1 sat at 1.97 heads and
# never attacked, while its 79-unit army was worth several times the enemy's.
ATTACK_RATIO = 1.5
# The door's ratio, separate from the pocket's.  ``_attack_target`` requires
# 1.5x what answers *at the target*; requiring 1.5x the entire visible enemy
# mobile force on top of that needs a 2.25x advantage against an AI that
# out-produces us, which r27b env3 measured as never opening (army 25.9K vs
# 19.9K for 1500 decisions, 4 ATTACK presses in the whole match).
ATTACK_FLOOR_RATIO = float(os.environ.get("RA2_ATTACK_FLOOR", "1.0"))
# The mobile span of the pocket test in ``_attack_target``.  ASSAULT_CELLS is
# how far a defending force answers from: units move, and an attack lands on a
# target that its neighbours reach in a few seconds, so the credit sum is taken
# over a ring roughly twice the 5.5-cell tower range.  Structures are not
# summed by distance at all -- ``_defence_reach`` reads each one's own weapon
# Range (6 cells or less for everything short of a Tesla, 7 for that, 8 for a
# Prism) and only what can fire on the target counts.  DEFENCE_REACH_MARGIN is
# the target's footprint: the attacker stands at the near edge, so a gun just
# past its nominal reach still covers the cell being shot at.
ASSAULT_CELLS = 14.0
DEFENCE_REACH_MARGIN = 1.5
# Round-29 arm switch: 1 restores the pre-2026-10-24 pocket, which summed every
# structure within STRUCTURE_CELLS.  The control arm uses it so the real-game
# difference belongs to the pocket model alone, with every other knob equal.
POCKET_LEGACY = os.environ.get("RA2_POCKET_LEGACY", "0") not in ("", "0")
STRUCTURE_CELLS = 7.0
# How long a chosen strike target is held.  r29a's median target run was 16
# decisions and its marches had a median start distance of 32-41 cells, so the
# lock has to outlast the walk: 900 frames is a minute of game time, the same
# span ``_start_push`` uses.  0 disables the lock (round-30 B arm).
STRIKE_HOLD_FRAMES = int(os.environ.get("RA2_STRIKE_HOLD_FRAMES", "900"))
# A held strike has to be making progress.  r30a env3 held one building for
# 150+ decisions at dmed 55 -> 14 and the building's hp never moved while the
# army went 25 -> 3: the group could not path into its own weapon range, and
# the lock kept pouring units at it.  After this many decisions with neither
# the army's distance nor the target's hp improving, the lock is dropped and
# the pointer is blacklisted for UNREACHABLE_FRAMES (the teacher then ranks the
# next target instead).
UNREACHABLE_SAMPLES = int(os.environ.get("RA2_UNREACHABLE_SAMPLES", "12"))
UNREACHABLE_FRAMES = int(os.environ.get("RA2_UNREACHABLE_FRAMES", "1800"))
UNREACHABLE_MARGIN = 1.0
UNREACHABLE_DAMAGE = 50.0
# An army that is out but can no longer take the field fight walks home
# instead of standing in the open.  r32a env3 (2026-10-25) fired it 11 times
# and lost at 1758 with army 0 by 1650, against 2448 in r31 without it: one
# game per arm is not evidence either way, so it ships off until a paired
# 3-seed run says otherwise.
WITHDRAW_OUTMATCHED = os.environ.get(
    "RA2_WITHDRAW_OUTMATCHED", "0") not in ("", "0")
# The least an attack candidate has to be worth.  A GI is the cheapest thing on
# the enemy's book (rulesmd [GI] Cost 200); everything below that is a prop --
# 360 rulesmd rows declare Cost=0 -- and marching an army to shoot one is the
# trade target23 measured (see _attack_target).
ATTACK_MIN_VALUE = 200
# What the prize has to be worth against what it answers with.  A beatable
# pocket is not a fight worth starting: target24 env2 step 2000 read
# ``tgt=war_miner:1400:14200`` with 30000 credits of army -- ``30000 >=
# 1.5x14200`` passes, so 52 units marched on one harvester guarded by a
# battalion, and were 10 by step 2150 while ``enemy_bld_hp`` went 20256 ->
# 20350.  The same trade appears 69 times across the four arms (the worst is
# 1400 of prize against a 15350 pocket, and a [NAWALL]-price ``tesla_reactor``
# against 8000).  Half the pocket is the floor: an isolated harvester (1400
# against 1400) passes, a defended one does not, and the army keeps the credits
# for a target it can actually take.
ATTACK_PRIZE_RATIO = 0.5
# The two distances of a committed push, see ``_army_committed``.  COMMIT_CELLS
# is the median distance from our base above which the field army counts as
# out on the map rather than at home; DEEP_THREAT_CELLS is the only raider
# distance that still recalls it, because a 16-cell picket is what the static
# defences and production can answer without walking a 76-unit army home.
COMMIT_CELLS = 24.0
DEEP_THREAT_CELLS = 10.0
# A push, once chosen, holds for a minute of game time (900 frames at 15 fps).
# Re-deciding it every step is why target17 env2 never pressed attack-visible
# once in two episodes: the first clash dropped the credit ratio under
# ATTACK_RATIO and the 16-cell ring walked the army home before its median
# distance ever reached COMMIT_CELLS.  The latch keeps the decision that was
# already made; a real breach still recalls through DEEP_THREAT_CELLS.
PUSH_HOLD_FRAMES = 900

# ---------------------------------------------------------------- combat doctrine
# (2026-10-24) Every measured match dies the same way: the army is paid for and
# then never fights.  ref1 env1 pressed 444 production orders and reached 56
# standing units, but `atk_ok=1` in 0 of 40 samples, `committed=1` in 0, and the
# enemy's visible unit count never fell by ten in 1963 decisions.  The cause is
# ordering, not tactics: the purchase rule below is true whenever money >= 400
# and army < 60, which is almost every decision, and it sits *above* every
# attack and defence rule in the same function.  Construction and buying
# outranked fighting, every single time.
#
# Two structural answers:
#  * COMBAT_PERIOD: the decision channel alternates.  Even decisions build and
#    buy, odd decisions fight.  Half of 6.2 decisions/s is still far more
#    production than one barracks and one factory can absorb.
#  * ENGAGE_*: local parity is enough for a fight in our half of the map.  The
#    old gate required 1.5x the enemy's *whole* visible mobile force, which
#    against an opponent that starts at 24 units and grows to 82 never opens.
COMBAT_PERIOD = int(os.environ.get("RA2_COMBAT_PERIOD", "2"))
ENGAGE_ARMY = 8
ENGAGE_CELLS = float(os.environ.get("RA2_ENGAGE_CELLS", "30"))
# Deploy posture (round 26, opt-in).  rulesmd [GGI] Deployer=yes / DeployFire=yes
# and [Para] 25 damage / ROF 15 / Range 5 against [M60] 15 / 20 / 4, so a dug-in
# Guardian GI is +67% damage, -25% fire interval and +1 cell.  The pose is only
# safe while the enemy is coming to us: a deployed soldier answers no MOVE or
# ATTACK order (2026-10-21 field diff), and the measured freeze (2026-10-22,
# 18 soldiers stuck for the rest of a match) is what kept this off.  Two guards
# here: always leave one soldier standing so GroupMode.ALL still moves, and
# force a stand-up after DEPLOY_MAX_HOLD decisions of holding.
DEPLOY_POSTURE = os.environ.get("RA2_DEPLOY_POSTURE", "0") == "1"
DEPLOY_MAX_HOLD = int(os.environ.get("RA2_DEPLOY_MAX_HOLD", "200"))
ENGAGE_RATIO = 1.0
# Focus fire.  `attack-raider` re-picked the nearest enemy on every decision,
# and a changing nearest enemy is a changing order: the group is re-tasked
# before a burst lands.  The latch holds one target until it dies or leaves the
# candidate list, or FIELD_HOLD_FRAMES passes (10 s at 15 fps).
FIELD_HOLD_FRAMES = int(os.environ.get("RA2_FIELD_HOLD", "150"))

# rulesmd marks unbuildable leftovers with TechLevel=-1 and the item mask does
# not read the field.  target10 env3 pressed [HOWI] Howitzer 181 times in one
# episode -- cost 750, TechLevel=-1, zero deliveries -- so the bank went to a
# button the engine refuses and the 32-unit army was GI and IFV.  The extractor
# carries the value; six catalog entries are negative (Hind Transport, Howitzer,
# Placeholder, Vladimir's Dreadnought, two ZZZ rows).
MIN_TECH_LEVEL = 0.0


def _own_money(adapter) -> int:
    return int(getattr(adapter, "_money", 0) or 0)


def _loaded_miner_slots(adapter) -> list[int]:
    """Miners that a return order would actually add something to.

    Two gates, both read off the first teacher-driven match, where this rule
    fired on 700 of 700 decisions: ``cargo > 0`` is true the moment the first
    ounce is taken, and re-issuing the return mission every decision held one
    miner in mission 12 for the whole run with money flat at its start value.
    """
    cargo = adapter.snapshot.get("cargo")
    if cargo is None or adapter._objects is None:
        return []
    cargo = np.asarray(cargo, dtype=np.float64)
    out = []
    for slot in adapter.mobile_slots:
        if slot >= cargo.size:
            continue
        type_ptr = int(adapter._objects[slot, 1])
        if not _is_miner_type(adapter, type_ptr):
            continue
        if int(adapter._objects[slot, 10]) == NATIVE_MISSION_RETURN:
            continue
        load = float(cargo[slot])
        capacity = _miner_capacity(adapter, type_ptr)
        if capacity > 0.0:
            if load < LOADED_FRACTION * capacity:
                continue
        elif load <= 0.0:
            continue
        out.append(int(slot))
    return out


def _explored_fraction(adapter) -> float:
    grid = getattr(adapter, "map_grid", None)
    known = grid.get("known") if grid is not None else None
    if known is None:
        return 1.0
    known = np.asarray(known, dtype=bool)
    if known.size == 0:
        return 1.0
    return float(np.count_nonzero(known)) / float(known.size)


def _pick_group(adapter,
                prefer: Optional[GroupMode] = None) -> Optional[GroupMode]:
    """Alternate INFANTRY/VEHICLES when both are available, else ALL.

    With a harvester alive, VEHICLES and ALL are both forbidden: ``GroupMode``
    expands by unit *kind* and a Chrono Miner is a vehicle, so either one pulls
    the economy off its cycle -- measured 2026-10-21, a miner on mission 10 went
    to mission 2 the moment DEFEND fired, and no match ever sold ore (money
    stayed flat at 200-300 for the whole game).  The alternation below used to
    break that rule on its own fallback path, and econfix4 env2 paid for it: the
    infantry were all deployed, INFANTRY went illegal, the fallback answered
    VEHICLES, and the one miner held cargo 20.0 on mission 2 with money flat at
    9100 for 450 decisions.  None means "nothing may be ordered" and the caller
    has to hold.
    """
    mask = adapter.mask["group"]
    if prefer is not None and bool(mask[int(prefer)]):
        return prefer
    # ALL moves the whole non-miner army in one press, which is what a defence or
    # a push needs.  It used to be forbidden whenever a harvester stood, because
    # group expansion pulled the miner off its engine-owned harvest/sell cycle.
    # That is now impossible: ``_select_units`` drops harvesters for every group,
    # at the one place executed orders resolve units (see 2026-10-21 measurements
    # there).  The kind groups stay as fallbacks for when ALL carries nothing.
    if bool(mask[int(GroupMode.ALL)]):
        return GroupMode.ALL
    frame = int(adapter.snapshot.get("frame", 0))
    order = ((GroupMode.INFANTRY, GroupMode.VEHICLES)
             if frame % 2 == 0
             else (GroupMode.VEHICLES, GroupMode.INFANTRY))
    for group in order:
        if bool(mask[int(group)]):
            return group
    return None


def _scout_slot(adapter, cell) -> Optional[int]:
    """One unit to walk the map with, instead of the whole army.

    target11 (2026-10-22) made SCOUT the idle default and answered it with
    ``_pick_group`` -> ALL: env5 pressed it 95 times and every money-poor
    stretch marched the entire field army to the farthest passable cell,
    leaving the base to the raiders.  The dog ruling scopes reconnaissance to
    the early dogs; once they are gone one combat unit takes the trip and the
    rest of the army holds.
    """
    dogs = [int(s) for s in adapter.mobile_slots
            if _is_dog_type(adapter, int(adapter._objects[s, 1]))]
    if dogs:
        return dogs[0]
    slots = _combat_slots(adapter)
    if not slots:
        return None
    return int(min(slots, key=lambda s: (
        adapter._object_cell(s)[0] - cell[0]) ** 2 +
        (adapter._object_cell(s)[1] - cell[1]) ** 2))


def _skip(reason: str) -> TeacherDecision:
    return TeacherDecision(
        CommanderAction(mode=CommandMode.NOOP, group=GroupMode.ALL),
        "scenario-skip:" + reason)


def _miner_count(adapter) -> int:
    """Own harvesters standing on the map, on whatever mission they happen to be."""
    objects = adapter._objects
    if objects is None or not objects.size:
        return 0
    own = int(adapter._own_house)
    return sum(1 for slot in range(len(objects))
               if int(objects[slot, 2]) == own and (int(objects[slot, 6]) & 1)
               and _is_miner_type(adapter, int(objects[slot, 1])))


def _first_miner(adapter, bank: int) -> Optional[int]:
    """A harvester to buy while the ore income is still carried by one vehicle.

    The mask already dropped anything the queue has spoken for, so the only rule
    left here is the reserve: a 1400-credit miner may not be the reason the base
    cannot rebuild a wall.
    """
    if _miner_count(adapter) >= MINER_CAP:
        return None
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or not _is_miner_type(adapter, int(item.pointer_self)):
            continue
        if int(item.cost) + MINER_RESERVE > bank:
            continue
        if adapter._already_producing(item):
            continue
        if best is None or int(item.cost) < best[0]:
            best = (int(item.cost), int(item_id))
    return None if best is None else best[1]


def _queue_idle(adapter, kind: int) -> bool:
    """Whether the production queue of this kind has nothing promised in it."""
    queued, _ = adapter._production_backlog()
    return not any(int(item.kind) == int(kind) and
                   int(item.pointer_self) in queued
                   for item in adapter.items.values())


def _first_item(adapter, building: bool) -> Optional[int]:
    """The best item the factories are not already making.

    Buildings are taken cheapest-first by role; mobile purchases are taken by
    damage they actually do against the armour the enemy is fielding (see
    _combat_score), and price only breaks ties.

    ``_produce`` answers an order for something already in the queue with a
    *successful-looking* no-op (ok=True, commands=0), so a gate that ignores
    that state never clears: the econfix1 collection episode pressed PRODUCE on
    all 500 decisions while money climbed 14200 -> 15200, and every one of those
    labels was a no-op.

    Price order with its infantry -> vehicles -> aircraft kind rank survives only
    for names the extractor has no row for, and it exists because the legality
    probe needs 20 decisions to clear a refused press: the ids that came first in
    the 2026-10-21 probe were 412..482: War Miner, Truck, DeathDummy, YDUM, ZZZ
    Useless -- every one refused, while the infantry the opening does land sit
    above them.  A whole episode bought nothing with that ordering.
    """
    bank = _own_money(adapter)
    rank = {int(QueueKind.INFANTRY): 0, int(QueueKind.VEHICLE): 1,
            int(QueueKind.AIRCRAFT): 2}
    if bank >= VEHICLE_TIER:
        rank = {int(QueueKind.VEHICLE): 0, int(QueueKind.INFANTRY): 1,
                int(QueueKind.AIRCRAFT): 2}
    # A harvester may be *bought* (it mines by itself, see MINER_CAP) but is never
    # ordered, so below the cap the ore income is the first thing money goes to
    # and above it no miner is ever taken -- the army would only park it.  The
    # construction vehicle has its own rule below, which only fires once the yard
    # is gone.
    if not building:
        miner = _first_miner(adapter, bank)
        if miner is not None:
            return miner
        dog = _first_dog(adapter)
        if dog is not None:
            return dog
        if _air_seen(adapter) and _aa_mobile_count(adapter) < AA_MOBILE_TARGET:
            aa = _first_aa_mobile(adapter, bank)
            if aa is not None:
                return aa
    undeployable = _mcv_pointers(adapter)
    enemy_armor = _enemy_armor(adapter)
    # target15 env3 ep1 (2026-10-22) ran four miners through their own cycle at
    # money=291, yet the bank sat at 10150 after the base died: produce-reinvest
    # opens at 400 and this function can only answer with what 400 buys, so the
    # 700-credit Grizzly was never affordable for a single decision.  While the
    # factory stands and a heavy is on the board, hold the bank for a real
    # anti-armour purchase instead of draining it into 2.5-dps infantry.
    save_for_heavy = (not building and _enemy_heavy_seen(adapter)
                      and _war_factory_stands(adapter))
    # Two independent production queues, one decision channel.  aa1 env2
    # (2026-10-24) pressed 240 vehicles and 39 infantry over 2350 decisions: the
    # War Factory was refilled every time it drained while the Barracks sat idle,
    # because the value ranking always has a tank to offer.  The standing army
    # never passed 9 while the Computer fielded 57 -> 72, and the enemy's own
    # army is mostly conscripts.  Feed whichever queue is empty before spending
    # on the other; when both are empty or both are busy the score decides.
    prefer = None
    if not building and PREFER_IDLE_QUEUE:
        infantry_idle = _queue_idle(adapter, int(QueueKind.INFANTRY))
        vehicle_idle = _queue_idle(adapter, int(QueueKind.VEHICLE))
        if infantry_idle and not vehicle_idle:
            prefer = int(QueueKind.INFANTRY)
        elif vehicle_idle and not infantry_idle:
            prefer = int(QueueKind.VEHICLE)
    best_building = None
    best_scored = None
    best_off = None
    best_unknown = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None:
            continue
        if _unbuildable(item):
            continue
        is_building = item.kind == int(QueueKind.BUILDING)
        if is_building != building:
            continue
        # Affordability is the mask's job now: it subtracts what the factory
        # queues have already promised, see NativeCommanderAdapter.
        # _production_backlog.  buildtrace env1 (2026-10-22) pressed ``IFV`` on
        # 584 of 1000 decisions because nothing here could see the orders that
        # were still unpaid, and the bank went 14200 -> 2 by decision 800.
        queued = adapter._already_producing(item)
        if is_building:
            if queued:
                continue
            key = (int(item.cost), int(item_id))
            if best_building is None or key < best_building[0]:
                best_building = (key, int(item_id))
            continue
        if (_is_miner_type(adapter, int(item.pointer_self)) or
                int(item.pointer_self) in undeployable):
            continue
        if _is_air_item(item):
            # target16 (2026-10-22) pressed BlackHawk Transport 22 times in
            # env1 ep1, 40 in env3 ep2 and 43 in another arm -- 22k-43k credits
            # of a 1000-credit helicopter with zero enemy structures destroyed
            # in any episode.  Absolute DPS ranked it (13.1) above GI (10.0) and
            # Grizzly (3.8 against the armour actually fielded), and
            # save_for_heavy only guards the window where a heavy is visible.
            # The teacher has no air doctrine; flying things stay out of the
            # bank, whether the catalog files them under vehicles or aircraft.
            continue
        score = _combat_score(adapter, item, enemy_armor)
        if score is None:
            if not queued and not save_for_heavy:
                key = (rank.get(int(item.kind), 3), int(item.cost), int(item_id))
                if best_unknown is None or key < best_unknown[0]:
                    best_unknown = (key, int(item_id))
            continue
        # A unit that does no damage to what is actually fielded is not a
        # purchase, it is a donation: 77 of these died in 50 decisions at the
        # own base while the raid stood on the buildings (guard1 env2,
        # ``army_near=77`` at step 1450 -> 36 at step 1500).
        if score < MIN_PURCHASE_DPS:
            continue
        # The army exists to remove a base, and buildings do not move: if no
        # structure armour takes damage, the purchase is a defender at best.
        # This is what keeps the dog (bought only through _first_dog) and the
        # Chrono Commando -- 2000 credits, Verses 0 at wood/steel/concrete --
        # out of the army the bank is converting into.
        structure = _structure_score(adapter, item)
        if structure is not None and structure < MIN_PURCHASE_DPS:
            continue
        if save_for_heavy and score < HEAVY_MIN_DPS:
            continue
        if queued:
            continue
        key = (-score, int(item.cost), int(item_id))
        if prefer is not None and int(item.kind) != prefer:
            if best_off is None or key < best_off[0]:
                best_off = (key, int(item_id))
            continue
        if best_scored is None or key < best_scored[0]:
            best_scored = (key, int(item_id))
    if best_building is not None:
        return best_building[1]
    if best_scored is not None:
        return best_scored[1]
    if best_off is not None:
        return best_off[1]
    return best_unknown[1] if best_unknown is not None else None


def _war_factory_stands(adapter) -> bool:
    """A vehicle factory by name, not just any member of the factory group.

    The factory prerequisite group also answers to the Service Depot.  target9
    env1 (2026-10-22) stood Barracks, two Refineries, Power Plant and a Depot at
    step 900 with the War Factory already razed; build-role read the group as
    satisfied and never asked for the factory back.  By 1000 the yard was gone
    too, and with it every vehicle, including the rescue construction vehicle.
    """
    return any("war factory" in _type_name(adapter,
                                           int(adapter._objects[s, 1]))
               for s in adapter.own_building_slots)


def _missing_role_item(adapter) -> Optional[int]:
    """The cheapest structure of the first base role that does not stand yet.

    Roles are the engine's own prerequisite groups, in the order a match needs
    them: power (-1), ore refinery (-6), barracks (-3), war factory (-2).  Price
    cannot order a base: once a barracks stands, the cheapest legal building is
    Sandbags at 25, and an opening that follows price walls itself in and never
    reaches a factory -- which is what the old ``own_buildings < 3`` cap was
    really holding back.  A role that is destroyed gets rebuilt; the factory
    role is matched by the War Factory's name because its group is shared with
    the Service Depot.
    """
    if not adapter.prerequisite_map:
        return None
    my_slots = adapter._owned_building_slots()
    for code in BUILD_ROLES:
        grp = adapter._group_slots(code)
        if code == -2:
            if _war_factory_stands(adapter):
                continue
        elif not grp or my_slots & grp:
            continue
        candidates = [(int(item.cost), int(item_id))
                      for item_id in np.nonzero(adapter.mask["item_id"])[0]
                      for item in [adapter.items.get(int(item_id))]
                      if item is not None
                      and int(item.kind) == int(QueueKind.BUILDING)
                      and int(item.array_index) in grp
                      and (code != -2 or
                           "war factory" in str(item.name).lower())
                      and not adapter._already_producing(item)]
        if candidates:
            return int(min(candidates)[1])
    return None


def _standing_in_group(adapter, grp: set[int]) -> int:
    """How many of my *objects* answer to one prerequisite group.

    Counted per object, not per owned slot: `_owned_building_slots` returns a
    set of ``[BuildingTypes]`` indexes, so two Ore Refineries would read as one
    and an expansion rule built on set membership would order a third, fourth
    and fifth refinery forever.
    """
    return sum(1 for slot in adapter.own_building_slots
               if adapter._building_slot.get(
                   int(adapter._objects[slot, 1])) in grp)


def _is_defense_type(adapter, type_ptr: int) -> bool:
    """``IsBaseDefense=yes`` from rulesmd, with the name list as fallback.

    The name list knew four of the eight base defenses; Prism Cannon, Patriot,
    Tesla Coil, Flak Cannon, Battle Bunker and Gattling Cannon were invisible
    to it, so buying a Prism would never have counted as a defense at all.
    """
    row = _row_for(adapter, type_ptr)
    if row is not None and "is_base_defense" in row:
        return bool(row.get("is_base_defense"))
    name = _type_name(adapter, type_ptr)
    return any(needle in name for needle in DEFENSE_NAMES)


def _defense_count(adapter) -> int:
    return sum(1 for slot in adapter.own_building_slots
               if _is_defense_type(adapter, int(adapter._objects[slot, 1])))


def _ground_defense_count(adapter) -> int:
    """Static guns that can hurt a ground wave.  The AA battery is budgeted
    separately: round25 (2026-10-24) let four Patriots fill DEFENSE_TARGET and
    the base finished the match with no Pill Box and no Prism at all.
    """
    return sum(1 for slot in adapter.own_building_slots
               if _is_defense_type(adapter, int(adapter._objects[slot, 1]))
               and not _is_aa_type(adapter, int(adapter._objects[slot, 1])))


def _is_prism(adapter, type_ptr: int) -> bool:
    return "prism" in _type_name(adapter, int(type_ptr))


def _prism_count(adapter) -> int:
    return sum(1 for slot in adapter.own_building_slots
               if _is_prism(adapter, int(adapter._objects[slot, 1])))


def _plain_ground_defense_count(adapter) -> int:
    """Ground defenses that are not Prism Towers: the budget the plain ring
    fills before the siege tier is bought (PRISM_TARGET).
    """
    return sum(1 for slot in adapter.own_building_slots
               if _is_defense_type(adapter, int(adapter._objects[slot, 1]))
               and not _is_aa_type(adapter, int(adapter._objects[slot, 1]))
               and not _is_prism(adapter, int(adapter._objects[slot, 1])))


HEAVY_ARMOR_NAMES = ("heavy", "medium")


def _enemy_composition(adapter) -> tuple[float, float, float]:
    """(air, armour, infantry) credit shares of the visible enemy mobile force.

    rulesmd ships the original AI's own valuation of every base defense --
    ``AntiInfantryValue`` / ``AntiArmorValue`` / ``AntiAirValue`` (Pill Box
    25/10/0, Patriot 0/0/25, Prism 25/25/0) -- so the mix the Computer fields
    is exactly what picks the answer.  Without it every defense purchase was
    "cheapest available", which is a Pill Box forever.
    """
    air = armour = infantry = 0.0
    for slot in adapter.target_slots:
        if int(adapter._objects[slot, 6]) & OBJECT_IS_BUILDING:
            continue
        row = _row_for(adapter, int(adapter._objects[slot, 1]))
        if row is None:
            continue
        value = float(row.get("value") or 1.0)
        if _is_air_row(row):
            air += value
        elif str(row.get("armor", "")) in HEAVY_ARMOR_NAMES:
            armour += value
        else:
            infantry += value
    total = air + armour + infantry
    if total <= 0.0:
        # Nothing visible: keep the opening mix the two Pill Boxes answer.
        return 0.0, 0.5, 0.5
    return air / total, armour / total, infantry / total


def _defense_item(adapter) -> Optional[int]:
    """The next static base defense, or None while one stands in the way.

    A standing defense is counted per object, not per catalog entry: one entry
    owns the ``[GAPILL]`` slot and two emplacements answer to it, exactly like
    the refineries `_standing_in_group` exists for.  A destroyed one drops the
    count and is bought again -- the point of the rule is that the yard stops
    being the first thing a raid reaches.  The bank test keeps a reserve so the
    emplacement never eats the credit the army queue is about to need.
    """
    if not adapter.prerequisite_map or not _owns_base(adapter):
        return None
    if adapter._pending_press is not None:
        return None
    # Air first once the enemy has shown one: a Kirov kills a base faster than
    # any ground wave, and two Patriots are the cheapest thing that reaches it.
    # Below that the ground ring still comes first (two Pill Boxes cover the
    # opening rush), so the AA layer never delays the defence that keeps the
    # yard alive.
    air = _air_seen(adapter)
    ground = _ground_defense_count(adapter)
    if air or ground >= 2:
        target = AA_TARGET_AIR if air else AA_TARGET
        if _aa_count(adapter) < target:
            bank = _own_money(adapter)
            best_aa = None
            for item_id in np.nonzero(adapter.mask["item_id"])[0]:
                item = adapter.items.get(int(item_id))
                if item is None or int(item.kind) != int(QueueKind.BUILDING):
                    continue
                if not _is_aa_type(adapter, int(item.pointer_self)):
                    continue
                row = _row_for(adapter, int(item.pointer_self))
                draw = float(row.get("power") or 0.0) if row else 0.0
                if _power_balance(adapter) + draw < AA_POWER_FLOOR:
                    continue
                if int(item.cost) + DEFENSE_RESERVE > bank:
                    continue
                if adapter._already_producing(item):
                    continue
                key = (int(item.cost), int(item_id))
                if best_aa is None or key < best_aa[0]:
                    best_aa = (key, int(item_id))
            if best_aa is not None:
                return best_aa[1]
    if ground >= DEFENSE_TARGET and _prism_count(adapter) >= PRISM_TARGET:
        return None
    plain = _plain_ground_defense_count(adapter)
    bank = _own_money(adapter)
    share_air, share_armor, share_inf = _enemy_composition(adapter)
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) != int(QueueKind.BUILDING):
            continue
        row = _row_for(adapter, int(item.pointer_self))
        if row is None or not row.get("is_base_defense"):
            if not _is_defense_type(adapter, int(item.pointer_self)):
                continue
        # Once the plain ring is full, the only ground purchase left is the
        # siege tier; without this the picker keeps choosing the cheaper Pill
        # Box forever and the Prism budget is unreachable.
        if plain >= DEFENSE_TARGET and "prism" not in str(item.name).lower():
            continue
        if int(item.cost) + DEFENSE_RESERVE > bank:
            continue
        if adapter._already_producing(item):
            continue
        if not DEFENSE_TABLE:
            key = (0.0, int(item.cost), int(item_id))
        else:
            weight = 0.0
            if row is not None:
                # The structure must actually be able to hurt this mix: a Patriot
                # scores zero against a ground wave, so it is never bought "for
                # the price" while tanks are the threat.
                weight = (float(row.get("anti_infantry") or 0.0) * share_inf +
                          float(row.get("anti_armor") or 0.0) * share_armor +
                          float(row.get("anti_air") or 0.0) * share_air)
                # Heavy armour outranges both the Pill Box (5.5) and the Sentry
                # Gun; a Prism Cannon reaches 8 and carries 50% against steel, so
                # once tanks dominate it is worth the 3x price.
                if share_armor >= 0.5 and float(row.get("range") or 0.0) >= 8.0:
                    weight *= 1.8
            if weight <= 0.0:
                continue
            # Best answer per credit first, then cheaper breaks the tie.
            key = (-weight / max(int(item.cost), 1), int(item.cost),
                   int(item_id))
        if best is None or key < best[0]:
            best = (key, int(item_id))
    return None if best is None else best[1]


def _factory_target(adapter, bank: int) -> int:
    """War Factories wanted at this bank: the configured floor, or FACTORY_MAX.

    Only when the money cannot be spent through the line that exists: the bank
    is at least FACTORY_BANK and the vehicle queue is not idle.  A busy queue at
    a fat bank is the one state where another factory buys throughput instead
    of sitting in the build list.
    """
    base = SCALE_TARGETS.get(-2, SCALE_TARGET)
    if bank < FACTORY_BANK or _queue_idle(adapter, int(QueueKind.VEHICLE)):
        return base
    return max(base, FACTORY_MAX)


def _scale_item(adapter, army: int) -> Optional[int]:
    """The next expansion structure, or None while the army or bank is too thin.

    Every long match has ended the same way: six own structures against the
    computer's 22-32, with the bank at 15-18K.  build4 env127 (2026-10-22) was
    complete from step 100 -- Power Plant, Ore Refinery, Barracks, War Factory,
    Construction Yard, Service Depot -- and died at 771, because BUILD_ROLES
    wants exactly one of each role and no rule ever asked for a second refinery
    or a second factory.  rulesmd puts ``BuildLimit=1`` only on tech buildings
    and heroes; ``[GAREF]`` and ``[GAWEAP]`` carry no limit, so the second one
    was always legal.

    Refinery first: it is the sell point the miners drive to, so it doubles what
    income can be banked per decision.  The factory comes second because it
    doubles the queue the bank is already overflowing.  Power, barracks and yard
    stay one apiece -- rebuilding a razed role is `build-role`'s job and that
    rule runs above this one.
    """
    if not adapter.prerequisite_map or not _owns_base(adapter):
        return None
    bank = _own_money(adapter)
    if army < SCALE_MIN_ARMY:
        return None
    # One expansion order per probe window.  `_already_producing` can only name
    # the item the probe is watching, so with the refinery press unconfirmed the
    # scan would fall through to the factory -- and press *that* on every decision
    # until the queue column updates, buying up to four War Factories at 2000 each.
    if adapter._pending_press is not None:
        return None
    # Lowest standing/target ratio first, so the build order follows the shape
    # the army needs rather than finishing one role before starting the next.
    # fac1 (2026-10-24) is the failure this replaces: the refinery target of
    # five sat ahead of the factory in SCALE_ROLES, so `wf` was 1 in every arm
    # while the bank paid for a third and fourth refinery.
    reserve = max(SCALE_RESERVE, TECH_RESERVE) \
        if _tech_pending(adapter, army) else SCALE_RESERVE
    wants = []
    for rank, code in enumerate(SCALE_ROLES):
        grp = adapter._group_slots(code)
        if not grp:
            continue
        target = SCALE_TARGETS.get(code, SCALE_TARGET)
        if code == -2 and FACTORY_DYNAMIC:
            target = _factory_target(adapter, bank)
        if code == -6 and REF_FOLLOWS_MINERS:
            target = max(SCALE_TARGET,
                         min(target, (_miner_count(adapter) + 1) // 2))
        standing = _standing_in_group(adapter, grp)
        if standing >= target:
            continue
        wants.append((standing / float(target), rank, grp))
    for _ratio, _rank, grp in sorted(wants, key=lambda w: (w[0], w[1])):
        candidates = [(int(item.cost), int(item_id))
                      for item_id in np.nonzero(adapter.mask["item_id"])[0]
                      for item in [adapter.items.get(int(item_id))]
                      if item is not None
                      and int(item.kind) == int(QueueKind.BUILDING)
                      and int(item.array_index) in grp
                      and int(item.cost) + reserve <= bank
                      and not adapter._already_producing(item)]
        if candidates:
            return int(min(candidates)[1])
    return None


def _standing_named(adapter, needles) -> bool:
    """Whether one of my standing structures answers to any of these name parts."""
    return any(any(needle in _type_name(adapter, int(adapter._objects[slot, 1]))
                   for needle in needles)
               for slot in adapter.own_building_slots)


def _tech_pending(adapter, army: int) -> bool:
    """Whether a link of the siege chain is still missing and affordable to want.

    ``_tech_item`` runs above ``_scale_item`` and the produce rule, but all
    three spend the same bank, and the two lower rules only keep 400 back: at
    2000-2499 credits a refinery or a tank won the race against the 2500 the
    radar needs, decision after decision.  The watch game (2026-10-25) reached
    the Airforce HQ at 950 and the lab never.  An order is only an order if the
    lower rules leave the money for it.

    Gated on the same army floor `_tech_item` uses: below it the tech link is
    not buyable anyway, so the reserve would only starve the opening.
    """
    return army >= TECH_MIN_ARMY and any(
        not _standing_named(adapter, needles) for needles in TECH_CHAIN)


def _power_balance(adapter) -> int:
    """Net power of the standing structures, in rulesmd units ([GAPOWR] +200).

    Read from the same rules table the purchase rules use, one row per standing
    object, so a defense that costs -50 is charged the moment it stands rather
    than the moment someone notices the base went dark.
    """
    table = _combat_table()
    name_of = {int(item.pointer_self): str(item.name)
               for item in adapter.items.values()}
    total = 0
    for slot in adapter.own_building_slots:
        row = table.get(name_of.get(int(adapter._objects[slot, 1]), ""))
        if row is not None and row.get("is_building"):
            total += int(float(row.get("power") or 0.0))
    return total


def _power_item(adapter) -> Optional[int]:
    """A power plant while the standing base is at or near negative power.

    Sits above `build-defense` and `build-tech` because both add load: the air
    layer alone is -200 and the tech chain another -150.  Unknown building names
    carry no row and count as zero, exactly like the -0 structures rulesmd gives
    a Construction Yard, so the rule fails toward "build the plant" only when the
    rows it does know already outweigh the plants.
    """
    if not adapter.prerequisite_map or not _owns_base(adapter):
        return None
    if _power_balance(adapter) >= POWER_RESERVE:
        return None
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) != int(QueueKind.BUILDING):
            continue
        row = _combat_table().get(str(item.name))
        if row is None or float(row.get("power") or 0) <= 0:
            continue
        if adapter._already_producing(item):
            continue
        key = (int(item.cost), int(item_id))
        if best is None or key < best[0]:
            best = (key, int(item_id))
    return None if best is None else best[1]


def _repair_cooldown(adapter, name: str) -> dict:
    """Per-pointer frame stamps for one repair channel, created on first use."""
    table = getattr(adapter, name, None)
    if not isinstance(table, dict):
        table = {}
        try:
            setattr(adapter, name, table)
        except AttributeError:
            pass
    return table


def _repair_target(adapter) -> Optional[int]:
    """Slot of the structure most worth a wrench press, or None.

    The Construction Yard first -- rulesmd gives it `TechLevel=-1`, so it is the
    one structure that cannot be rebuilt -- then the lowest health ratio.  Only
    structures whose rulesmd `[strength]` reached the adapter can be judged, and
    the press is stamped per pointer and skipped while the structure's HP is
    still climbing: the wrench event is a toggle, so pressing a repair that is
    already running turns it off.
    """
    if not adapter.repair_slots or _own_money(adapter) < REPAIR_MIN_MONEY:
        return None
    frame = int((adapter.snapshot or {}).get("frame", 0) or 0)
    pressed = _repair_cooldown(adapter, "_teacher_repair_pressed")
    on = getattr(adapter, "wrench_on", frozenset())
    best = None
    for slot in adapter.repair_slots:
        ptr = int(adapter._objects[slot, 0])
        if ptr in on:
            # The wrench event toggles: a press on a structure that is already
            # repairing stops it.  HP is climbing, so leave it alone.
            continue
        if frame - int(pressed.get(ptr, -REPAIR_REPRESS_FRAMES)) < \
                REPAIR_REPRESS_FRAMES:
            continue
        type_ptr = int(adapter._objects[slot, 1])
        strength = int(adapter._strength_by_type.get(type_ptr, 0))
        if strength <= 0:
            continue
        ratio = int(adapter._objects[slot, 5]) / float(strength)
        if ratio >= REPAIR_HP:
            continue
        rank = (0 if adapter._is_base_type(type_ptr) else 1, ratio)
        if best is None or rank < best[0]:
            best = (rank, ptr, slot)
    if best is None:
        return None
    pressed[best[1]] = frame
    return best[2]


def _depot_repair_slot(adapter) -> Optional[int]:
    """Slot of a damaged vehicle to dock at the Service Depot, or None.

    `Mission::Repair` is the depot pad; the same dock is also what lifts a
    terror drone off a hull, so a vehicle that has been drilled is sent here
    rather than shot.  The pad takes one vehicle, and the adapter holds that
    vehicle out of every order pool until it is repaired (r37: without the
    hold, 15 accepted docks carried 0 vehicles onto the pad).  So this rule
    sends the *nearest* damaged one and then stays quiet while the dock holds.
    """
    if not adapter.damaged_vehicle_slots or adapter._depot_slot() is None:
        return None
    if _own_money(adapter) < REPAIR_MIN_MONEY:
        return None
    if getattr(adapter, "docked_vehicle_slots", None):
        return None
    frame = int((adapter.snapshot or {}).get("frame", 0) or 0)
    sent = _repair_cooldown(adapter, "_teacher_depot_sent")
    pad = adapter._depot_cell()
    if pad is None:
        return None
    best = None
    for slot in adapter.damaged_vehicle_slots:
        ptr = int(adapter._objects[slot, 0])
        if frame - int(sent.get(ptr, -REPAIR_REPRESS_FRAMES)) < \
                REPAIR_REPRESS_FRAMES:
            continue
        type_ptr = int(adapter._objects[slot, 1])
        strength = int(adapter._strength_by_type.get(type_ptr, 0))
        if strength <= 0:
            continue
        ratio = int(adapter._objects[slot, 5]) / float(strength)
        if ratio >= REPAIR_VEHICLE_HP:
            continue
        dist = adapter._distance_to(slot, pad)
        if best is None or dist < best[0]:
            best = (dist, ptr, slot)
    if best is None:
        return None
    sent[best[1]] = frame
    return best[2]


def _tech_item(adapter, army: int) -> Optional[int]:
    """The next link of the siege tech chain, or None while it is not time.

    `build-scale` already buys the second power plant, refinery and factory, and
    `_first_item` already ranks units by the damage they do -- so the only thing
    missing for a Prism is the two buildings its `Prerequisite=GAWEAP,GATECH`
    asks for.  This rule buys those, in chain order: the Battle Lab is not
    offered until the Airforce Command stands (rulesmd puts GATECH behind the
    `RADAR` pseudo-group, whose Allied member is [GAAIRC]), so only the first
    absent link is ever considered.

    Both links are gated the same way the economy rules are: a standing yard and
    War Factory (the tank is built at the factory, so the chain is dead money if
    it burns), `TECH_MIN_ARMY` units so a match that has not fielded anything
    cannot spend 3000 credits on buildings, the second power plant first, and a
    bank that keeps `TECH_RESERVE` back for the army.  Once the lab stands this
    returns None and `_first_item` takes the tank by itself -- the table puts
    [Comet] at 36.67 dps against structure armour and 13.75 against heavy, above
    Grizzly (9.98 / 11.51) and GI (7.50 / 5.00), so the ranking needs no help.
    """
    if not adapter.prerequisite_map or not _owns_base(adapter):
        return None
    if not _war_factory_stands(adapter):
        return None
    if army < TECH_MIN_ARMY or adapter._pending_press is not None:
        return None
    power = adapter._group_slots(-1)
    if not power or _standing_in_group(adapter, power) < TECH_MIN_POWER:
        return None
    bank = _own_money(adapter)
    for needles in TECH_CHAIN:
        if _standing_named(adapter, needles):
            continue
        best = None
        for item_id in np.nonzero(adapter.mask["item_id"])[0]:
            item = adapter.items.get(int(item_id))
            if item is None or int(item.kind) != int(QueueKind.BUILDING):
                continue
            name = str(item.name).lower()
            if not any(needle in name for needle in needles):
                continue
            if int(item.cost) + TECH_RESERVE > bank:
                continue
            if adapter._already_producing(item):
                continue
            key = (int(item.cost), int(item_id))
            if best is None or key < best[0]:
                best = (key, int(item_id))
        return None if best is None else best[1]
    return None


def _owns_base(adapter) -> bool:
    """Whether a Construction Yard still stands.

    ``is_base`` is the catalog's own marker for the yard.  It is also the only
    building the structure sidebar hangs on: once it dies, every structure
    prerequisite fails and the item mask goes to zero -- dagger_nom_env1 lost
    the yard at decision 800, the factory at 1000, and then read ``legal=0`` for
    the next 1100 decisions with 18700 credits unspent.
    """
    return any(adapter._is_base_type(int(adapter._objects[slot, 1]))
               for slot in adapter.own_building_slots)


def _mcv_pointers(adapter) -> set[int]:
    """Type pointers of every construction vehicle in the catalog.

    Read from the name rather than a ``DeploysInto`` field because the bridge's
    item record does not carry one; rulesmd gives exactly three of them (AMCV /
    SMCV / PCV, all ``DeploysInto=*CNST``), and the mask's ownership filter
    leaves only ours legal.
    """
    return {int(item.pointer_self) for item in adapter.items.values()
            if "construction vehicle" in str(item.name).lower()}


def _mcv_item(adapter) -> Optional[int]:
    """The construction vehicle the mask currently offers, if any.

    rulesmd: ``[AMCV] Cost=3000, Prerequisite=GAWEAP,GADEPT,
    DeploysInto=GACNST, TechLevel=10`` while ``[GACNST]`` is ``TechLevel=-1``
    with no prerequisite of its own -- so the vehicle is the only entry in the
    catalog that can ever produce a Construction Yard.  ``GADEPT`` is the
    **Allied Service Depot** (800, ``Prerequisite=GAWEAP,GACNST``), not a Battle
    Lab; both of its makers have to stand before the yard dies, because nothing
    structural can be produced afterwards.
    """
    pointers = _mcv_pointers(adapter)
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) == int(QueueKind.BUILDING):
            continue
        if int(item.pointer_self) not in pointers:
            continue
        if adapter._already_producing(item):
            continue
        key = (int(item.cost), int(item_id))
        if best is None or key < best[0]:
            best = (key, int(item_id))
    return None if best is None else best[1]


def _mcv_gap_item(adapter) -> Optional[int]:
    """The cheapest structure the construction vehicle still wants built.

    ``Prerequisite=GAWEAP,GADEPT`` reaches us as two positive
    ``[BuildingTypes]`` slot numbers, so the rescue's own prerequisite list
    names the insurance buildings exactly -- which slots those buildings are is
    something the catalog answers better than a hardcoded group code, and the
    answer differs per faction.

    Insurance is not an opening move.  The skirmish start already stands a War
    Factory, so ``[GADEPT]`` is legal on decision 0 and this rule -- which used
    to sit above every economy rule -- made the Service Depot the first
    structure of the match (watch1 env3, 2026-10-25): 800 credits into a
    vehicle rebuild while the base still had one power plant, one refinery and
    no radar, and the Airforce HQ did not stand until decision 950.  The gate is
    the radar the siege line is built on, the same bank reserve the tech chain
    keeps, and the yard/factory that make the depot worth anything.

    Radar alone was still too early (r34, three arms): the depot costs 800 and
    the lab 2000, so between a 2300 and a 3500 bank this rule won every time and
    all three arms pressed the depot (542-650) a full 400-600 decisions before
    the Battle Lab (974-1500).  The user's stated order is radar -> lab ->
    depot, so the depot now waits for the lab itself.  The cost is real: until
    the lab stands, a lost MCV has no rebuild pad.  The lab is also what makes
    the siege line (and therefore any win) possible, so it is the one that must
    not lose the race.
    """
    if _mcv_item(adapter) is not None:
        return None
    if not _standing_named(adapter, ("airforce command", "gaairc")):
        return None
    if not _standing_named(adapter, ("battle lab", "gatech")):
        return None
    if not _war_factory_stands(adapter):
        return None
    bank = _own_money(adapter)
    my_slots = adapter._owned_building_slots()
    want = set()
    for item in adapter.items.values():
        if "construction vehicle" not in str(item.name).lower():
            continue
        for raw in item.prerequisites:
            if int(raw) > 0 and int(raw) not in my_slots:
                want.add(int(raw))
    if not want:
        return None
    best = None
    for item_id in np.nonzero(adapter.mask["item_id"])[0]:
        item = adapter.items.get(int(item_id))
        if item is None or int(item.kind) != int(QueueKind.BUILDING):
            continue
        if int(item.array_index) not in want or adapter._already_producing(item):
            continue
        if int(item.cost) + TECH_RESERVE > bank:
            continue
        key = (int(item.cost), int(item_id))
        if best is None or key < best[0]:
            best = (key, int(item_id))
    return None if best is None else best[1]


def _mcv_slot(adapter) -> Optional[int]:
    """A live construction vehicle, for the press that turns it into a yard."""
    pointers = _mcv_pointers(adapter)
    for slot in adapter.mobile_slots:
        if int(adapter._objects[slot, 1]) in pointers:
            return int(slot)
    return None


def _rescue_cells(adapter, slot: int) -> dict:
    """{cell: presses} recorded for this vehicle's deploy attempts."""
    ptr = int(adapter._objects[slot, 0])
    seen = adapter._rescue_deploy
    if seen is None or seen[0] != ptr:
        return {}
    return dict(seen[1])


def _rescue_deploy_presses(adapter, slot: int,
                           cell: Optional[tuple[int, int]] = None) -> int:
    """How often this vehicle has been told to deploy at a cell.

    build5 env3 (2026-10-22) measured the button: the Construction Yard went
    ``CY=NO`` at step 650, one live AMCV stayed on the map, and the rule fired
    260 of the remaining 340 decisions with a yard count of zero the whole time.
    The ring only has the Ctrl+D toggle (opcode 1) and the DLL's real
    ``DeploysInto`` entry (opcode 4) freezes the game thread and is refused with
    code=94, so a cell that has already swallowed the allowed presses is done --
    and every extra press is a label that teaches the policy a dead button.
    Counted per cell because the engine's verdict is about the ground under the
    vehicle: a cell may refuse the footprint while the next one accepts it.
    """
    cell = adapter._object_cell(slot) if cell is None else cell
    key = (int(cell[0]), int(cell[1]))
    return int(_rescue_cells(adapter, slot).get(key, 0))


def _record_rescue_deploy(adapter, slot: int) -> None:
    ptr = int(adapter._objects[slot, 0])
    cell = adapter._object_cell(slot)
    cells = _rescue_cells(adapter, slot)
    cells[cell] = cells.get(cell, 0) + 1
    adapter._rescue_deploy = (ptr, cells)


def _deploy_blockers(adapter, slot: int,
                     cell: tuple[int, int]) -> list[tuple[int, int]]:
    """Cells of the yard's footprint that would refuse the deploy.

    Three sources, all read from the same observation the learner gets: the
    passability byte, the known-cell view, and the objects' own cells.  The
    vehicle itself is excluded -- it stands inside its own footprint -- but
    every other friendly or visible enemy object inside the 3x3 is a blocker,
    because their reserved destination cells count before they arrive (probe
    2026-10-24: two Grizzlies ordered into the square blocked a deploy on
    otherwise open ground).
    """
    x, y = int(cell[0]), int(cell[1])
    blocked: list[tuple[int, int]] = []
    passable = adapter._passable
    known = adapter._known_cells
    for dx in range(-DEPLOY_FOOTPRINT, DEPLOY_FOOTPRINT + 1):
        for dy in range(-DEPLOY_FOOTPRINT, DEPLOY_FOOTPRINT + 1):
            cx, cy = x + dx, y + dy
            if passable is not None:
                if cy < 0 or cx < 0 or cy >= passable.shape[0] or \
                        cx >= passable.shape[1] or not bool(passable[cy, cx]):
                    blocked.append((cx, cy))
            if known is not None and 0 <= cy < known.shape[0] and \
                    0 <= cx < known.shape[1] and not bool(known[cy, cx]):
                blocked.append((cx, cy))
    ptr = int(adapter._objects[slot, 0])
    for other in list(adapter._own_slots) + list(adapter._target_slots):
        if other == slot or int(adapter._objects[other, 0]) == ptr:
            continue
        ox, oy = adapter._object_cell(other)
        if abs(ox - x) <= DEPLOY_FOOTPRINT and abs(oy - y) <= DEPLOY_FOOTPRINT:
            blocked.append((ox, oy))
    return blocked


def _deploy_spot(adapter, slot: int,
                 tried: set[tuple[int, int]]) -> Optional[tuple[int, int]]:
    """Nearest cell near the vehicle whose 3x3 footprint is clear."""
    x, y = adapter._object_cell(slot)
    for radius in range(0, DEPLOY_SPOT_RADIUS + 1):
        ring = [(x + dx, y + dy)
                for dx in range(-radius, radius + 1)
                for dy in range(-radius, radius + 1)
                if max(abs(dx), abs(dy)) == radius]
        ring.sort(key=lambda c: ((c[0] - x) ** 2 + (c[1] - y) ** 2, c[1], c[0]))
        for cell in ring:
            if cell in tried or _deploy_blockers(adapter, slot, cell):
                continue
            return cell
    return None


def choose_teacher_action(adapter) -> TeacherDecision:
    mask = adapter.mask
    role = _missing_role_item(adapter)
    if role is not None:
        item = adapter.items[role]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=role, queue=int(item.kind)),
            "build-role")

    # Rebuild a lost base, ahead of every spending rule.  Without a yard the
    # match is already decided -- the AI took it at decision 800 in
    # dagger_nom_env1 and the army then had 1400 decisions of unspent pay and no
    # way to convert it -- so the 3000 the vehicle costs is bought before
    # infantry is, and the vehicle is deployed as soon as it is on the map.
    if not _owns_base(adapter):
        slot = _mcv_slot(adapter)
        if slot is not None:
            cell = adapter._object_cell(slot)
            ptr = int(adapter._objects[slot, 0])
            frame = int((adapter.snapshot or {}).get("frame", 0) or 0)
            walk = adapter._rescue_move
            if walk is not None and (walk[0] != ptr or walk[1] == cell or
                                     frame - int(walk[2]) >= DEPLOY_MOVE_TIMEOUT):
                adapter._rescue_move = None
                walk = None
            # Deploy in place only when the yard's square is clear.  The engine
            # drops the order otherwise (user ruling 2026-10-24); pressing it
            # anyway is what build5 env3 recorded 260 times.
            if _rescue_deploy_presses(adapter, slot, cell) < RESCUE_DEPLOY_TRIES \
                    and not _deploy_blockers(adapter, slot, cell) \
                    and adapter.deploy_settled \
                    and mask["mode"][int(CommandMode.DEPLOY)] \
                    and mask["group"][int(GroupMode.SLOT)] \
                    and mask["unit_slot"][slot]:
                adapter._rescue_move = None
                _record_rescue_deploy(adapter, slot)
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.DEPLOY,
                                    group=GroupMode.SLOT, unit_slot=slot),
                    "deploy-rescue-base")
            tried = {c for c, presses in _rescue_cells(adapter, slot).items()
                     if presses >= RESCUE_DEPLOY_TRIES}
            if len(tried) < RESCUE_CELL_MAX:
                spot = _deploy_spot(adapter, slot, tried)
                due = walk is None or frame - int(walk[2]) >= RESCUE_MOVE_REISSUE
                if spot is not None and spot != cell:
                    if due and mask["mode"][int(CommandMode.MOVE)] \
                            and mask["group"][int(GroupMode.SLOT)] \
                            and mask["unit_slot"][slot]:
                        adapter._rescue_move = (ptr, spot, frame)
                        return TeacherDecision(
                            CommanderAction(mode=CommandMode.MOVE,
                                            group=GroupMode.SLOT,
                                            unit_slot=slot,
                                            target_x=spot[0],
                                            target_y=spot[1]),
                            "move-rescue-base")
                    # Hold the turn while the vehicle walks.  `_select_units`
                    # does not drop a construction vehicle from an ALL group,
                    # so falling through would let the next attack order drag
                    # it off the clear cell it was sent to.
                    return TeacherDecision(
                        CommanderAction(mode=CommandMode.NOOP,
                                        group=GroupMode.ALL),
                        "rescue-move-wait")
        mcv = None if slot is not None else _mcv_item(adapter)
        if mcv is not None:
            item = adapter.items[mcv]
            return TeacherDecision(
                CommanderAction(mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                                item_id=mcv, queue=int(item.kind)),
                "produce-rescue-base")

    # ---- fight first -------------------------------------------------------
    # A raider inside the ring outranks every build and purchase below.  ref1
    # env1 (2026-10-24) pressed BUILD on the Battle Lab for 71 consecutive
    # decisions (steps 1248-1324): each one returned from this function before
    # the defence rules were reached, so the base took that wave unanswered.
    enemies = _enemy_targets(adapter)
    combat = _combat_slots(adapter)
    enemy_mobile = [int(s) for s in enemies
                    if not int(adapter._objects[s, 6]) & OBJECT_IS_BUILDING]
    own_buildings = len(adapter.own_building_slots)
    base_threat = [s for s in enemy_mobile
                   if _enemy_distance_cells(adapter, s) < BASE_THREAT_CELLS]
    # Local parity is enough when the fight is in our half of the map.  The
    # global gate needs 1.5x everything the enemy owns, which against 24 -> 82
    # units never opens; a wave 30 cells from the base is a different problem
    # and is exactly the fight the four Pill Boxes and our own guns cover.
    army_value = _force_value(adapter, combat)
    may_attack = _attack_allowed(army_value,
                                 _force_value(adapter, enemy_mobile))
    committed = _army_committed(adapter)
    air_seen = _air_seen(adapter)
    cover = _cover_ring(adapter, air_seen)
    local = [s for s in enemy_mobile
             if _enemy_distance_cells(adapter, s) <
             _local_band(may_attack, committed, air_seen, cover)]
    engage = bool(local) and len(combat) >= ENGAGE_ARMY and \
        army_value >= ENGAGE_RATIO * _force_value(adapter, local)
    if may_attack or committed:
        # A picket must not pin an army that can take the fight to the enemy;
        # only a breach of the base itself turns a push around.
        base_threat = [s for s in base_threat
                       if _enemy_distance_cells(adapter, s) < DEEP_THREAT_CELLS]
    # Air raiders get their own, longer ring (see AIR_THREAT_CELLS).  They stay
    # in this list even while a push is committed: the bombs are aimed at the
    # base, and a Kirov that reaches it costs more than the push gains.  The
    # posture and hold rules keep reading `base_threat`, so a distant airship
    # never puts the infantry into a dug-in pose.
    air_threat = [s for s in enemy_mobile
                  if s not in base_threat and _is_air_slot(adapter, s)
                  and _enemy_distance_cells(adapter, s) < AIR_THREAT_CELLS]
    field_threats = base_threat + air_threat
    # Time slice.  While a fight is available every other decision goes to
    # defence and attack, so the purchase rule cannot own the channel; when no
    # fight is available the counter is not consulted and nothing changes.
    fight_available = bool(field_threats) or engage or may_attack or committed
    combat_slot = fight_available and COMBAT_PERIOD > 0 and \
        (_decision_index(adapter) % COMBAT_PERIOD) == 1
    # A deployed soldier answers no move or attack order, so the stand-up press
    # has to come first; the block that issues it sits further down.
    down = [s for s in adapter.deployed_slots
            if _is_infantry(adapter, s) and s in adapter.deploy_slots]
    streak = (int(getattr(adapter, "_teacher_down_streak", 0) or 0) + 1
              if down else 0)
    try:
        adapter._teacher_down_streak = streak
    except AttributeError:
        pass
    # Holding the pose is a decision too: while the enemy is on the base and no
    # push is underway, dug-in soldiers keep firing and must not be stood up.
    # The streak cap is the hard guard against the measured freeze.
    hold = (DEPLOY_POSTURE and bool(down) and bool(base_threat)
            and not may_attack and not committed
            and streak <= DEPLOY_MAX_HOLD)
    stand_up = bool(down) and not hold and adapter.deploy_settled and \
        bool(mask["mode"][int(CommandMode.DEPLOY)])
    # Recovery outranks construction.  A deployed soldier answers no move or
    # attack order, so standing the squad back up must happen before any build
    # or purchase can return: while the enemy is outside the ring `combat_slot`
    # is false, and a stand-up press sitting below the build rules is never
    # reached (2026-10-24, r26a env1: 71 DEPLOY presses of thrash and a squad
    # still down 48 steps after the raider left the 16-cell ring).
    if stand_up and mask["group"][int(GroupMode.SLOT)]:
        slot = int(down[0])
        if mask["unit_slot"][slot]:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.DEPLOY,
                                group=GroupMode.SLOT, unit_slot=slot),
                "stand-up-deployed")
    # Dig in before the combat slice: a raider inside the ring is exactly the
    # state the posture is for, and once the first soldier is down `hold` keeps
    # the attack-raider rule below from walking a dug-in squad at it.
    slot = _deploy_posture_press(adapter, mask, base_threat, may_attack,
                                 committed)
    if slot is not None:
        return TeacherDecision(
            CommanderAction(mode=CommandMode.DEPLOY,
                            group=GroupMode.SLOT, unit_slot=int(slot)),
            "deploy-posture")
    if combat_slot and field_threats and own_buildings and not stand_up \
            and not hold:
        if mask["mode"][int(CommandMode.ATTACK)]:
            target = _field_target(adapter, field_threats)
            raid_group = _pick_group(adapter)
            if target is not None and raid_group is not None and \
                    mask["group"][int(raid_group)]:
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.ATTACK,
                                    group=raid_group, target_slot=int(target)),
                    "attack-raider")
        if mask["mode"][int(CommandMode.DEFEND)]:
            defend_cell = _guard_post(adapter, base_threat)
            defend_group = _pick_group(adapter)
            if defend_cell is not None and defend_group is not None:
                return TeacherDecision(
                    CommanderAction(
                        mode=CommandMode.DEFEND, group=defend_group,
                        target_x=int(defend_cell[0]),
                        target_y=int(defend_cell[1])),
                    "defend-base")

    # Wrench before any purchase.  A structure at a quarter health is cheaper to
    # fix than to lose (the mode stops at full health by itself), and every rule
    # below spends from the same bank -- rebuilding a 2000-credit refinery while
    # the damaged one still stands is the wrong receipt.  The mask only carries
    # REPAIR when a damaged structure (or a damaged vehicle and a depot) exists,
    # so this block is dormant on an undamaged base.
    if mask["mode"][int(CommandMode.REPAIR)]:
        slot = _repair_target(adapter)
        if slot is not None:
            cell = adapter._object_cell(slot)
            return TeacherDecision(
                CommanderAction(mode=CommandMode.REPAIR,
                                group=GroupMode.ALL,
                                target_x=int(cell[0]), target_y=int(cell[1])),
                "repair-building")
        # A drilled vehicle is sent to the Service Depot pad: the dock repairs
        # it and lifts the terror drone, which no amount of shooting at the
        # hull can undo.
        vehicle = _depot_repair_slot(adapter)
        if vehicle is not None and mask["group"][int(GroupMode.SLOT)] \
                and mask["unit_slot"][vehicle]:
            depot = adapter._depot_slot()
            cell = adapter._object_cell(int(depot))
            return TeacherDecision(
                CommanderAction(mode=CommandMode.REPAIR,
                                group=GroupMode.SLOT, unit_slot=int(vehicle),
                                target_x=int(cell[0]), target_y=int(cell[1])),
                "repair-vehicle")

    # Two emplacements before the second refinery.  The Computer's first real
    # push reaches the base before the expansion economy has paid for itself
    # (target12: yard gone by decision 700-1350 in all four arms), and a
    # structure that shoots by itself is the only defender that is guaranteed
    # to still be there when the field army is on the other flank.
    # Above the defenses because a battery that is browned out is furniture:
    # parallel1 env3 held three plants and still stood at -35, and its four
    # Patriots never fired while 46 units went to 11.
    power = _power_item(adapter)
    if not combat_slot and power is not None:
        item = adapter.items[power]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=power, queue=int(item.kind)),
            "build-power")

    defense = _defense_item(adapter)
    if not combat_slot and defense is not None:
        item = adapter.items[defense]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=defense, queue=int(item.kind)),
            "build-defense")

    # The chain that makes a building kill possible.  Above `build-scale` so the
    # 3000 credits of tech buildings are not spent on a third refinery first,
    # below the defenses so the yard is not the thing that dies while the lab is
    # still on the pad.
    army = _army_size(adapter)
    tech = _tech_item(adapter, army)
    if not combat_slot and tech is not None:
        item = adapter.items[tech]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=tech, queue=int(item.kind)),
            "build-tech")

    # The depot is insurance, not the opening.  It sat above the whole build
    # order until 2026-10-25 and spent 800 on a rebuild pad while the radar and
    # the lab were still missing; the order the user asked for is
    # radar -> lab -> depot.  Below `build-tech` so the chain that makes a
    # building kill possible is bought first: dagger_nom_env1 had Power Plant,
    # Refinery, Barracks and War Factory and never a Service Depot, so [AMCV]
    # stayed masked for all 2174 decisions and the yard's death at 800 was
    # already terminal at that point.
    gap = _mcv_gap_item(adapter)
    if gap is not None:
        item = adapter.items[gap]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=gap, queue=int(item.kind)),
            "build-rescue-insurance")

    # A complete base is not a big base.  Sits under the rebuild-and-rescue rules
    # -- a razed role has to come back before a second one is wanted -- and above
    # every unit purchase, because the bank these matches die holding (15-18K) is
    # exactly the money that was going into infantry the AI could walk over.
    scale = _scale_item(adapter, army)
    if not combat_slot and scale is not None:
        item = adapter.items[scale]
        return TeacherDecision(
            CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                            item_id=scale, queue=int(item.kind)),
            "build-scale")
    if not adapter.mobile_slots:
        item_id = _first_item(adapter, building=False)
        item = adapter.items.get(item_id) if item_id is not None else None
        if item is not None:
            return TeacherDecision(
                CommanderAction(
                    mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                    item_id=int(item_id), queue=int(item.kind)),
                "produce-first-item")
        return TeacherDecision(
            CommanderAction(mode=CommandMode.NOOP, group=GroupMode.ALL),
            "no-mobile-units")

    enemies = _enemy_targets(adapter)
    own_buildings = len(adapter.own_building_slots)

    # Economy labels are state-driven, not clock-driven.
    army = _army_size(adapter)
    money = _own_money(adapter)
    # Same claim as the expansion rule above: the tank queue must not eat the
    # bank the radar and the lab are waiting on.
    floor = (max(PRODUCE_FLOOR, TECH_RESERVE)
             if _tech_pending(adapter, army) else PRODUCE_FLOOR)
    if army < 3 or (not combat_slot and money >= floor and
                    (army < ARMY_CAP or money >= SPEND_SURPLUS)):
        item_id = _siege_tank_item(adapter)
        if item_id is not None:
            item = adapter.items[item_id]
            return TeacherDecision(
                CommanderAction(
                    mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                    item_id=item_id, queue=int(item.kind)),
                "produce-siege-tank")
        item_id = _first_item(adapter, building=False)
        if item_id is not None:
            item = adapter.items[item_id]
            return TeacherDecision(
                CommanderAction(
                    mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                    item_id=item_id, queue=int(item.kind)),
                "produce-reinvest" if army >= 3 else "produce-low-army")
    # Only a raider is a threat.  A structure never walks toward the base, and
    # on this knife-fight map the Computer's 40 buildings creep to within ten
    # cells, so counting them made DEFEND permanent: the army parked on the
    # base cell while the base was razed around it (build6 env1, 194 presses).
    combat = _combat_slots(adapter)
    enemy_mobile = [int(s) for s in enemies
                    if not int(adapter._objects[s, 6]) & OBJECT_IS_BUILDING]
    # The value gate decides whether to leave; it does not recall an army that
    # is already out.  Re-checking it every decision is what stranded target16's
    # 76 units 41 cells from home with the ratio below 1.5 after the first
    # clash (2026-10-22): they stood in Guard while the enemy rebuilt.
    army_value = _force_value(adapter, combat)
    may_attack = _attack_allowed(army_value,
                                 _force_value(adapter, enemy_mobile))
    base_threat = [s for s in enemies
                   if not int(adapter._objects[s, 6]) & OBJECT_IS_BUILDING
                   and _enemy_distance_cells(adapter, s) < BASE_THREAT_CELLS]
    committed = _army_committed(adapter)
    if may_attack or committed:
        # The 16-cell ring is only a recall while the army cannot take the
        # fight to the enemy.  target17 env2 (2026-10-22) pressed
        # attack-visible zero times in two episodes -- 94 and 107
        # attack-raider presses, army 5-14 cells from home, enemy_bld_hp
        # 13.9K -> 22.5K.  A picket the four static guns and the queue can
        # answer must not pin a 30+ unit army; only a breach of the base
        # itself turns a push around.  See _army_committed.
        base_threat = [s for s in base_threat
                       if _enemy_distance_cells(adapter, s) < DEEP_THREAT_CELLS]

    # DEPLOY is a recovery command, never a posture.  The ring's opcode is a
    # toggle over a *mixed* pool -- one press flips every infantry it selects --
    # so this used to be a pair of rules that each demanded a pure group:
    # ``ready and not down`` to dig in, ``down and not ready`` to rise.  A mixed
    # squad satisfies neither, and mixed is the normal state as soon as one
    # soldier dies or a replacement walks out of the barracks.  Measured
    # 2026-10-22 (dagger_nom_env1, 2174 decisions): two presses put 20 infantry
    # down at decision 111, the group went mixed, and 18 of them stayed in the
    # deploy pose for the rest of the match.  A deployed soldier answers no move
    # order, so the 43 defend-base presses below it went to units that could not
    # walk; the Con Yard fell at 800 and the War Factory at 1000, and after that
    # 18 legal production items went unpressed with the bank at 18700 (a razed
    # base is not rebuildable -- see below).
    #
    # Digging in is only safe when the squad is already standing where the fight
    # is, which needs a own-unit-to-enemy range test this teacher does not have.
    # The measured value of the pose is zero (env3 spent almost the whole match
    # with ``down`` <= 2 and still lost 28 units -> 4), and its cost is a frozen
    # army, so the press is reserved for undoing the pose.

    # Pull the army home while the base is being taken.  This rule used to be
    # gated on `mobile_slots < 8`, so a match with 15-49 standing units never
    # defended at all: DEFEND dropped to 0 while every building was razed, and
    # the nine loaded miners left had no refinery to sell at (2026-10-21,
    # reinvest s=123/125, both losses with my_buildings=0).  It sits below the
    # deploy rules because a deployed soldier answers no move order -- the squad
    # has to be stood up before it can walk back.
    # A raider inside the ring is a target, not a rally point.  DEFEND walks the
    # army to the base cell and stops there, and target10 env5 (2026-10-22) stood
    # 25 units on that cell while the Computer took two refineries and the
    # barracks off the flanks: the enemy that dies is the one the group is
    # ordered onto, and ATTACK carries the object click.
    # `not hold`: while the deploy posture owns the squad, neither ATTACK nor
    # DEFEND is legal for a dug-in soldier, and pressing them burns the turn the
    # posture needs to stand units back up.
    if base_threat and own_buildings and not hold:
        if mask["mode"][int(CommandMode.ATTACK)]:
            target = _field_target(adapter, base_threat)
            raid_group = _pick_group(adapter)
            if target is not None and raid_group is not None and \
                    mask["group"][int(raid_group)]:
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.ATTACK,
                                    group=raid_group, target_slot=int(target)),
                    "attack-raider")
        if mask["mode"][int(CommandMode.DEFEND)]:
            defend_cell = _guard_post(adapter, base_threat)
            defend_group = _pick_group(adapter)
            if defend_cell is not None and defend_group is not None:
                return TeacherDecision(
                    CommanderAction(
                        mode=CommandMode.DEFEND, group=defend_group,
                        target_x=int(defend_cell[0]),
                        target_y=int(defend_cell[1])),
                    "defend-base")

    # Never order a harvester.  Not RETURN, not HARVEST, not a group that
    # contains one: drive to ore, load, drive to the refinery, sell and repeat
    # is the engine's own loop, and every order we add re-targets the vehicle
    # out of it.  Both failure shapes are measured -- hand-issued RETURN fired
    # 555 times in one match while cargo sat at 12.0/10.0, and `assign-idle-miner`
    # fired on 126 of 300 decisions in econfix4 env3 while both holds stayed
    # full at 20.0 and money only ever fell.

    # Attack with the units that are not harvesting, and only once there is a
    # mass to attack with: two units chasing the nearest visible contact is how
    # both reinvest matches spent 300-445 decisions feeding squads into the AI
    # one at a time while the base burned behind them.
    # Local parity is enough when the fight is in our half of the map.  The
    # global gate needs 1.5x everything the enemy owns, which against 24 -> 82
    # units never opens; a wave 30 cells from the base is a different problem
    # and is exactly the fight the four Pill Boxes and our own guns cover.
    local = [s for s in enemy_mobile
             if _enemy_distance_cells(adapter, s) <
             _local_band(may_attack, committed, air_seen, cover)]
    engage = bool(local) and len(combat) >= ENGAGE_ARMY and \
        army_value >= ENGAGE_RATIO * _force_value(adapter, local)
    if engage and not (may_attack or committed) and \
            mask["mode"][int(CommandMode.ATTACK)]:
        target = _field_target(adapter, local)
        group = _pick_group(adapter)
        if target is not None and group is not None and \
                mask["group"][int(group)]:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.ATTACK, group=group,
                                target_slot=int(target)),
                "attack-field")

    if enemies and (may_attack or committed) and \
            mask["mode"][int(CommandMode.ATTACK)]:
        yard = (_enemy_yard(adapter)
                if SIEGE and army >= SIEGE_MIN_ARMY else None)
        if yard is not None:
            group = _pick_group(adapter)
            if group is not None and bool(mask["group"][int(group)]):
                _start_push(adapter)
                combat = _combat_slots(adapter)
                # Mass before entering: r62 pressed the yard at dmin=9 while the
                # median was 23-74 cells out, so the head traded alone and the
                # yard never lost a hit point.  A staging ring outside the base
                # lets the column gather first.
                tx, ty = adapter._object_cell(yard)
                spread = (adapter._median_distance([int(s) for s in combat],
                                                   tx, ty) if combat else 0.0)
                if combat and spread > SIEGE_STAGE_AT:
                    stage = _stage_cell(adapter, yard, combat)
                    if stage is not None:
                        return TeacherDecision(
                            CommanderAction(
                                mode=CommandMode.ATTACK, group=group,
                                target_x=int(stage[0]),
                                target_y=int(stage[1])),
                            "siege-stage")
                # An army that out-ranges the base ring shoots the yard from
                # outside it; one that does not walks in, which is what r61
                # measured (20 units -> 6, yard hp 1000 untouched).
                stand = _standoff_cell(adapter, yard, combat)
                if stand is not None:
                    return TeacherDecision(
                        CommanderAction(mode=CommandMode.ATTACK, group=group,
                                        target_x=int(stand[0]),
                                        target_y=int(stand[1])),
                        "siege-standoff")
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.ATTACK, group=group,
                                    target_slot=yard),
                    "siege-yard")
        # The global value gate opened the door; the pocket test picks the fight.
        # This used to be `min(enemies, _attack_priority)` -- the army's preferred
        # target with no reference to what defends it -- which is how target22's
        # 29 units walked into 24 Computer structures and lost 26 of them in 200
        # decisions.  No pocket is beatable, no attack: the army holds, and the
        # base threat rules above answer whatever comes instead.
        target = _attack_target(adapter, enemies, army_value)
        if target is not None:
            # One press, one army.  This used to send INFANTRY at the nearest
            # contact and VEHICLES only when the two sets were identical, so half
            # the force watched the other half die -- mob1 env2 attacked 104 times
            # and still lost five buildings inside 200 decisions.
            group = _pick_group(adapter)
            if group is not None and bool(mask["group"][int(group)]):
                attack = CommanderAction(mode=CommandMode.ATTACK,
                                         group=group,
                                         target_slot=target)
            else:
                tx, ty = adapter._object_cell(target)
                nearest = min(combat, key=lambda s:
                              (adapter._object_cell(s)[0] - tx) ** 2
                              + (adapter._object_cell(s)[1] - ty) ** 2)
                attack = CommanderAction(mode=CommandMode.ATTACK,
                                         group=GroupMode.SLOT,
                                         unit_slot=int(nearest),
                                         target_slot=target)
            _start_push(adapter)
            return TeacherDecision(attack, "attack-visible-target")

    # An army that can no longer take the field fight comes home -- but only
    # after every attack rule has been asked and declined.  r31a env3
    # (2026-10-25): at step 2100 ``atk_ok=0 committed=1`` with 37 units 38
    # cells out and 17600 of enemy mobile value against 12400 of ours -- no
    # attack was legal and no recall was due (the nearest raider was 11.3 cells
    # from home, outside DEEP_THREAT_CELLS), so the army stood in the open with
    # no order and lost 14 units in the next 50 decisions.  Standing still is
    # the worst of the three options: it neither fights nor leaves.  This is
    # also what stranded target16's 76 units in Guard at 41 cells.
    #
    # This used to sit *above* the attack rules and that made it self-sealing:
    # the siege branch needs ``may_attack or committed``, committed is true
    # while the push latch holds, and withdraw needs ``committed and not
    # may_attack`` -- so the moment the value gate closed, withdraw preempted
    # the siege on every decision and walked the army home.  r59 env1
    # (2026-10-26) fired withdraw-outmatched on 131 decisions: the siege route
    # went 119 -> 94 -> 66 while pressing, then back to 155 by step 1450 with
    # the yard at hp 1000 after 124 siege presses, and the army re-marched the
    # same 130 steps twice more.  ``_strike_target`` already lets go of a
    # target that neither closes nor bleeds, so a push that cannot progress
    # still ends; it does not need a recall to end it.
    if committed and not may_attack and own_buildings and not hold \
            and WITHDRAW_OUTMATCHED:
        defend_cell = _guard_post(adapter, base_threat or local)
        defend_group = _pick_group(adapter)
        if defend_cell is not None and defend_group is not None and \
                mask["mode"][int(CommandMode.DEFEND)]:
            return TeacherDecision(
                CommanderAction(
                    mode=CommandMode.DEFEND, group=defend_group,
                    target_x=int(defend_cell[0]),
                    target_y=int(defend_cell[1])),
                "withdraw-outmatched")

    cell = _first_passable_target(adapter)
    frame = int(adapter.snapshot.get("frame", 0) or 0)
    if cell is not None and frame % SCOUT_REISSUE_FRAMES < SCOUT_ISSUE_WINDOW \
            and mask["mode"][int(CommandMode.SCOUT)] and \
            mask["group"][int(GroupMode.SLOT)]:
        slot = _scout_slot(adapter, cell)
        if slot is not None and mask["unit_slot"][slot]:
            return TeacherDecision(
                CommanderAction(
                    mode=CommandMode.SCOUT, group=GroupMode.SLOT,
                    unit_slot=slot, target_x=cell[0], target_y=cell[1]),
                "scout-visible-map")

    # Idle units are posted around the yard instead of piling on one cell.
    # Below every attack/defence rule (a threat is answered first) and below
    # the scout, which is windowed: a formation is defence the base keeps, the
    # scout is information.
    if GUARD_SPREAD and not combat_slot and not base_threat \
            and not may_attack and not committed:
        spread = _home_spread(adapter)
        if spread is not None:
            slot, post = spread
            if mask["mode"][int(CommandMode.MOVE)] \
                    and mask["group"][int(GroupMode.SLOT)] \
                    and mask["unit_slot"][slot]:
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.MOVE,
                                    group=GroupMode.SLOT,
                                    unit_slot=int(slot),
                                    target_x=int(post[0]),
                                    target_y=int(post[1])),
                    "hold-post")

    return TeacherDecision(
        CommanderAction(mode=CommandMode.NOOP, group=GroupMode.ALL),
        "hold-no-target")


def choose_coverage_action(adapter, requested_mode: int) -> TeacherDecision:
    """Return one legal action for a requested mode, or NOOP.

    This is a data-coverage teacher, not a strength teacher.  It is used to
    ensure the learner sees MOVE/ATTACK/DEFEND/HARVEST/RETURN/PRODUCE/BUILD/
    SCOUT before a 10k dataset is declared complete.
    """
    mask = adapter.mask
    mode = int(requested_mode)
    if not mask["mode"][mode]:
        return TeacherDecision(
            CommanderAction(mode=CommandMode.NOOP, group=GroupMode.ALL),
            "coverage-unavailable:%d" % mode)

    if mode == int(CommandMode.MOVE):
        cell = _first_passable_target(adapter)
        if cell is not None:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.MOVE, group=GroupMode.ALL,
                                target_x=cell[0], target_y=cell[1]),
                "coverage:move")
    elif mode == int(CommandMode.DEFEND):
        cell = (_passable_near(adapter, adapter._base_cell)
                if adapter._base_cell else None)
        if cell is not None:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.DEFEND,
                                group=_pick_group(adapter) or GroupMode.ALL,
                                target_x=cell[0], target_y=cell[1]),
                "coverage:defend")
    elif mode == int(CommandMode.SCOUT):
        cell = _first_passable_target(adapter)
        if cell is not None:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.SCOUT,
                                group=_pick_group(adapter) or GroupMode.ALL,
                                target_x=cell[0], target_y=cell[1]),
                "coverage:scout")
    elif mode == int(CommandMode.ATTACK):
        enemies = _enemy_targets(adapter)
        if enemies:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.ATTACK,
                                group=GroupMode.ALL,
                                target_slot=enemies[0]),
                "coverage:attack")
    elif mode == int(CommandMode.HARVEST):
        return TeacherDecision(
            CommanderAction(mode=CommandMode.HARVEST,
                            group=GroupMode.ALL),
            "coverage:harvest")
    elif mode == int(CommandMode.RETURN):
        refs = adapter.refinery_slots
        if refs:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.RETURN,
                                group=GroupMode.ALL,
                                target_slot=refs[0]),
                "coverage:return")
    elif mode == int(CommandMode.DEPLOY):
        # Same direction as the expert rule: the exploration press may only undo
        # the deploy pose.  Pressing it over the whole mixed pool is what dug
        # 20 infantry into the sandbag pose at decision 111 in dagger_nom_env1.
        down = [s for s in adapter.deployed_slots
                if s in adapter.deploy_slots]
        if down:
            return TeacherDecision(
                CommanderAction(mode=CommandMode.DEPLOY,
                                group=GroupMode.SLOT, unit_slot=int(down[0])),
                "coverage:deploy")
    elif mode in (int(CommandMode.PRODUCE), int(CommandMode.BUILD)):
        want_building = mode == int(CommandMode.BUILD)
        for item_id in np.nonzero(mask["item_id"])[0]:
            item = adapter.items.get(int(item_id))
            if item is None:
                continue
            if want_building and item.kind != int(QueueKind.BUILDING):
                continue
            if not want_building and item.kind == int(QueueKind.BUILDING):
                continue
            return TeacherDecision(
                CommanderAction(
                    mode=mode, group=GroupMode.ALL,
                    item_id=int(item_id), queue=int(item.kind)),
                "coverage:" + ("build" if want_building else "produce"))
    return TeacherDecision(
        CommanderAction(mode=CommandMode.NOOP, group=GroupMode.ALL),
        "coverage-no-legal-target:%d" % mode)


def choose_scenario_action(adapter, scenario: Scenario) -> TeacherDecision:
    """State-conditioned labels for the rev4 scenario suite.

    A scenario is a state predicate, never an oracle: when the current state
    does not satisfy it the teacher returns a ``scenario-skip:*`` NOOP and the
    recorder must not store that step as supervision.
    """
    enemies = _enemy_targets(adapter)
    near_enemy = [s for s in enemies
                  if _enemy_distance_cells(adapter, s) < 20.0]
    if scenario == Scenario.LOW_ARMY_DEFEND:
        if len(adapter.mobile_slots) >= 8:
            return _skip("low-army-defend:army-ready")
        decision = choose_coverage_action(adapter, int(CommandMode.DEFEND))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("low-army-defend:no-defend-target")
        return TeacherDecision(decision.action, "scenario:low-army-defend")
    if scenario == Scenario.VISIBLE_ENEMY_ATTACK:
        if not enemies:
            return _skip("visible-enemy-attack:no-visible-enemy")
        decision = choose_coverage_action(adapter, int(CommandMode.ATTACK))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("visible-enemy-attack:mode-unavailable")
        return TeacherDecision(decision.action,
                               "scenario:visible-enemy-attack")
    if scenario == Scenario.NO_ENEMY_HARVEST:
        if enemies:
            return _skip("no-enemy-harvest:enemy-visible")
        decision = choose_coverage_action(adapter, int(CommandMode.HARVEST))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("no-enemy-harvest:mode-unavailable")
        return TeacherDecision(decision.action, "scenario:no-enemy-harvest")
    if scenario == Scenario.LOADED_RETURN:
        if not _loaded_miner_slots(adapter):
            return _skip("loaded-return:no-loaded-miner")
        decision = choose_coverage_action(adapter, int(CommandMode.RETURN))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("loaded-return:no-refinery")
        return TeacherDecision(decision.action, "scenario:loaded-return")
    if scenario == Scenario.BASE_THREAT:
        if not near_enemy:
            return _skip("base-threat:no-near-enemy")
        decision = choose_coverage_action(adapter, int(CommandMode.DEFEND))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("base-threat:no-defend-target")
        return TeacherDecision(decision.action, "scenario:base-threat")
    if scenario == Scenario.PRODUCE_BUILD:
        if len(adapter.mobile_slots) < 3:
            item_id = _first_item(adapter, building=False)
            if item_id is not None:
                item = adapter.items[item_id]
                return TeacherDecision(
                    CommanderAction(mode=CommandMode.PRODUCE,
                                    group=GroupMode.ALL,
                                    item_id=item_id, queue=int(item.kind)),
                    "scenario:produce")
        item_id = _first_item(adapter, building=True)
        if item_id is not None:
            item = adapter.items[item_id]
            return TeacherDecision(
                CommanderAction(mode=CommandMode.BUILD,
                                group=GroupMode.ALL,
                                item_id=item_id, queue=int(item.kind)),
                "scenario:build")
        return _skip("produce-build:no-affordable-item")
    if scenario == Scenario.SCOUT:
        if near_enemy:
            return _skip("scout:enemy-near")
        if _explored_fraction(adapter) >= 0.6:
            return _skip("scout:map-explored")
        decision = choose_coverage_action(adapter, int(CommandMode.SCOUT))
        if int(decision.action.mode) == int(CommandMode.NOOP):
            return _skip("scout:no-target-cell")
        return TeacherDecision(decision.action, "scenario:scout")
    return _skip("unknown-scenario")
