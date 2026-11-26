"""Offline checks for the rule teacher's economy and deploy gates."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env._native_commander_adapter_test import FakeFastState  # noqa: E402
from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.commander_teacher import (ANTI_ARMOR_FALLBACK, ASSAULT_CELLS,  # noqa: E402
                                   AA_DAMAGE_FLOOR,
                                   _aa_weapon_damage, _row_hits_air,
                                   ATTACK_MIN_VALUE, ATTACK_PRIZE_RATIO,
                                   ATTACK_FLOOR_RATIO, ATTACK_RATIO,
                                   ATTACK_VALUE, BASE_THREAT_CELLS, DOG_CAP,
                                   DOG_EARLY_FRAME, ENGAGE_CELLS, HEAVY_ARMOR,
                                   INVEST_RESERVE,
                                   LOADED_FRACTION, MINER_CAP, MIN_PURCHASE_DPS,
                                   RESCUE_DEPLOY_TRIES, SCALE_MIN_ARMY,
                                   SCALE_TARGETS,
                                   PRISM_TARGET,
                                   SCOUT_ISSUE_WINDOW, SCOUT_REISSUE_FRAMES,
                                   SPEND_SURPLUS, TECH_MIN_ARMY,
                                   TECH_MIN_POWER, TECH_RESERVE, VEHICLE_TIER,
                                   _army_committed, _army_size, _attack_allowed,
                                   _attack_priority, _attack_target,
                                   _combat_score, _combat_slots, _combat_table,
                                   _force_value,
                                   _pocket_rows, _pocket_values,
                                   _dog_count, _enemy_armor, _enemy_heavy_seen,
                                   _enemy_targets,
                                   _defense_count, _defense_item,
                                   _ground_defense_count, _air_threat,
                                   _plain_ground_defense_count, _prism_count,
                                   _first_aa_mobile, _first_dog, _first_item,
                                   _harvester_capacity, _loaded_miner_slots,
                                   _miner_count, _missing_role_item,
                                   _queue_idle, _local_band, _cover_ring,
                                   _deploy_posture_press, _is_infantry,
                                   _enemy_composition, _is_aa_type, _is_air_item,
                                   _is_naval_item, _factory_target, FACTORY_MAX,
                                   _power_balance, _power_item,
                                   _scale_item,
                                   _start_push, _standing_in_group, _tech_item,
                                   _unbuildable, _war_factory_stands,
                                   choose_teacher_action)
from env.native_commander_adapter import (DOG_PRESS_CAP,  # noqa: E402
                                          NATIVE_MISSION_HARVEST,
                                          NATIVE_MISSION_RETURN, CommanderItem,
                                          PRODUCE_PROBE_DECISIONS,
                                          PRODUCE_PROBE_FAILS,
                                          NativeCommanderAdapter)

GI_TYPE = 0x3010
MINER_TYPE = 0x3011
ENEMY_TYPE = 0x3012
CHEAP_TYPE = 0x3013
JUNK_TYPE = 0x3014
CIV_TYPE = 0x3015
MCV_TYPE = 0x3016
YARD_TYPE = 0x3017
DOG_TYPE = 0x3018
DEFENSE_TYPE = 0x3019
PRISM_TOWER_TYPE = 0x3046
PATRIOT_TYPE = 0x3072
HEAVY_TYPE = 0x3070
AIR_TYPE = 0x3071
TECH_HQ_TYPE = 0x3040
TECH_LAB_TYPE = 0x3041
PRISM_TYPE = 0x3042
TESLA_TYPE = 0x3043
GUARDIAN_TYPE = 0x3050
FLAK_TRACK_TYPE = 0x3060
POWER_TYPE = 0x3060
# rulesmd [GAREFN] "Allied Ore Refinery": Cost 2000, no weapon, not a base
# defense -- the soft structure a pocket must not price as a defender.
SOFT_TYPE = 0x3022
# What a real unit declares as its making, in the shape the engine hands it to
# us: a positive entry is a [BuildingTypes] slot, a negative one a group.
# rulesmd `[GAWEAP] Prerequisite=PROC,GAPILE,GACNST` arrives as (-6, 3, 2).
BARRACKS_SLOT = 5
PREQ = (BARRACKS_SLOT,)
BUILDING_TYPES = (0x3001, 0x3020, 0x3021)
BUILDING_SLOTS = (1, BARRACKS_SLOT, 6)
N_GI = 7
SIZE = 64


def _grid():
    return {"map_seq": 4, "width": SIZE, "height": SIZE,
            "quick": np.ones((SIZE, SIZE), dtype=np.uint8),
            "passability": np.zeros((SIZE, SIZE), dtype=np.uint8),
            "tiberium_value": np.zeros((SIZE, SIZE), dtype=np.float32)}


def build(cargo_value: float = 0.0, mission: int = 0, deployed: bool = False,
          mixed: bool = False,
          no_base: bool = False, mcv: bool = False,
          mcv_preq: tuple = PREQ,
          enemy_cell=None, enemy_discovered: bool = True, money: int = 0,
          ore: bool = False, queued: tuple = (), unit_preq: tuple = (),
          pending_queue: tuple = (), extra_miners: int = 0, pmap: dict = None,
          busy_factory: bool = False, civilian: bool = False,
          enemy_yard: bool = False, dogs: int = 0, dog_item: bool = False,
          near_building=None, defense_item: bool = False,
          defenses: int = 0, defense_name: str = "Allied Pill Box",
          war_factory: bool = False, tech_items: bool = False,
          tech_hq: bool = False, tech_lab: bool = False, prism: bool = False,
          guardian: bool = False, power_plant: bool = False,
          power_plant_standing: bool = False,
          enemy_buildings: int = 0, enemy_props: int = 0,
          second_enemy=None, gi: int = N_GI, aa_item: bool = False,
          prism_item: bool = False, enemy_air: bool = False,
          heavy_enemy: bool = False, standing_aa: int = 0,
          standing_prism: int = 0, flak_item: bool = False,
          blocked_cells: tuple = (), crowd: tuple = (),
          soft_buildings: int = 0, soft_cell: tuple = (28, 28)):
    """Three buildings, a foot squad, a harvester and one contact.

    Eight mobile units, no ore field and an empty bank account keep the
    produce/build/defend/harvest branches silent, so the assertion reads the
    rule under test rather than a higher-priority neighbour.

    ``no_base`` drops the Construction Yard object (the state that locked
    dagger_nom_env1 at ``legal=0``), and ``mcv`` puts a live construction
    vehicle on the map for the rescue rule to find.
    """
    fs = FakeFastState()
    rows = []
    for index, type_ptr in enumerate(BUILDING_TYPES):      # slots 0..2
        if no_base and index == 0:
            continue
        rows.append((0x1000 + type_ptr, type_ptr, 0x100,
                     2 * 256, 2 * 256, 1000, 1 | (1 << 9)))
    for index in range(gi):                                # slots 3..
        down = deployed or (mixed and index == 0)
        rows.append((0x2000 + index, GI_TYPE, 0x100,
                     (3 + index) * 256, 3 * 256, 100,
                     1 | (2 if down else 0)))
    if mcv:
        rows.append((0x7000, MCV_TYPE, 0x100, 6 * 256, 6 * 256, 1000, 1))
    for index, (cx, cy) in enumerate(crowd):
        rows.append((0x2100 + index, GI_TYPE, 0x100, cx * 256, cy * 256,
                     100, 1))
    rows.append((0x3000, MINER_TYPE, 0x100, 4 * 256, 5 * 256, 200, 1))
    miner_slot = len(rows) - 1
    for extra in range(extra_miners):
        rows.append((0x3100 + extra, MINER_TYPE, 0x100,
                     (8 + extra) * 256, 8 * 256, 200, 1))
    for extra in range(dogs):
        rows.append((0x8000 + extra, DOG_TYPE, 0x100,
                     (12 + extra) * 256, 12 * 256, 100, 1))
    rows.append((0x4000, ENEMY_TYPE, 0x200,
                 (enemy_cell[0]) * 256 if enemy_cell else 60 * 256,
                 (enemy_cell[1]) * 256 if enemy_cell else 60 * 256,
                 200, 1 | ((1 << 8) if enemy_discovered else 0)))
    if second_enemy is not None:
        cell = enemy_cell or (60, 60)
        rows.append((0x4100, second_enemy, 0x200,
                     cell[0] * 256, cell[1] * 256, 200,
                     1 | ((1 << 8) if enemy_discovered else 0)))
    if civilian:
        # A neutral prop: the catalog knows the type, but no factory makes it,
        # and it stands closer to the base than the real contact.
        rows.append((0x6000, CIV_TYPE, 0x300, 1 * 256, 1 * 256,
                     50, 1 | (1 << 8)))
    if enemy_yard:
        # The structural kill: far behind the contact, but the only target that
        # stops the Computer from rebuilding what is razed.
        rows.append((0x7100, YARD_TYPE, 0x200, 60 * 256, 60 * 256,
                     2000, 1 | (1 << 8) | (1 << 9)))
    if near_building:
        # A structure at the front of the enemy base: closer to the army than
        # the yard, and the one an attack has to remove first.
        rows.append((0x7200, BUILDING_TYPES[1], 0x200,
                     near_building[0] * 256, near_building[1] * 256,
                     800, 1 | (1 << 8) | (1 << 9)))
    for extra in range(enemy_buildings):
        # The rest of the base: what an attack on the contact actually has to
        # answer, and the reason the credit gate on units alone is not enough.
        rows.append((0x9300 + extra, TESLA_TYPE, 0x200,
                     (60 + extra % 3) * 256, (58 + extra // 3) * 256,
                     1500, 1 | (1 << 8) | (1 << 9)))
    for extra in range(enemy_props):
        # rulesmd [TRUCKA] "Truck": Cost 0, and one of the 360 such rows.  It
        # belongs to the enemy house, so `_enemy_targets` keeps it.  Priority
        # puts it last, but the pocket loop still returns it once nothing
        # valuable is beatable -- which is how target23's armies walked 38 cells
        # to shoot props (77 attack presses, hp_drop 603 and 45).
        rows.append((0x9400 + extra, JUNK_TYPE, 0x200,
                     (30 + extra) * 256, 30 * 256, 0, 1 | (1 << 8) | (1 << 9)))
    for extra in range(soft_buildings):
        # A cluster of unarmed enemy structures: cost without a gun.  Every one
        # of them used to add its credits to its neighbours' pockets, so four
        # refineries in a 2x2 block priced as 8000 and no building attack ever
        # cleared the gate.
        rows.append((0x9800 + extra, SOFT_TYPE, 0x200,
                     (soft_cell[0] + extra % 2) * 256,
                     (soft_cell[1] + extra // 2) * 256, 1000,
                     1 | (1 << 8) | (1 << 9)))
    for extra in range(defenses):
        rows.append((0x9100 + extra, DEFENSE_TYPE, 0x100,
                     (2 + extra) * 256, 2 * 256, 400, 1 | (1 << 9)))
    for extra in range(standing_aa):
        rows.append((0x9200 + extra, PATRIOT_TYPE, 0x100,
                     (5 + extra) * 256, 2 * 256, 900, 1 | (1 << 9)))
    for extra in range(standing_prism):
        rows.append((0x9600 + extra, PRISM_TOWER_TYPE, 0x100,
                     (7 + extra) * 256, 2 * 256, 600, 1 | (1 << 9)))
    if enemy_air:
        rows.append((0x9700, AIR_TYPE, 0x200, 30 * 256, 30 * 256, 1000,
                     1 | (1 << 8)))
    if heavy_enemy:
        rows.append((0x9710, HEAVY_TYPE, 0x200, 40 * 256, 40 * 256, 1000,
                     1 | (1 << 8)))
    for base, flag, ptr in ((0x9200, tech_hq, TECH_HQ_TYPE),
                            (0x9210, tech_lab, TECH_LAB_TYPE)):
        if flag:
            # The two chain links, standing: `_standing_named` reads them by
            # type pointer, exactly like the Pill Box emplacements above.
            rows.append((base, ptr, 0x100, 20 * 256, 2 * 256,
                         1000, 1 | (1 << 9)))
    if power_plant_standing:
        # rulesmd [GAPOWR]: Cost 800, Power +200.  The plant the standing base
        # is supposed to pay its load with.
        rows.append((0x9500, POWER_TYPE, 0x100, 6 * 256, 2 * 256,
                     1000, 1 | (1 << 9)))
    if queued:
        # Objects on the way: the engine has accepted the order and the type is
        # in limbo, which is what `_already_producing` reads.
        for index, type_ptr in enumerate(queued):
            rows.append((0x5000 + index, int(type_ptr), 0x100, 0, 0, 100, 1 | 4))
    objects = np.zeros((len(rows), 16), dtype=np.uint32)
    for slot, row in enumerate(rows):
        objects[slot, :7] = row
    objects[miner_slot, 10] = mission
    cargo = np.zeros((len(rows),), dtype=np.float32)
    cargo[miner_slot] = cargo_value

    snapshot = fs.snapshot
    snapshot.update({"objects": objects, "cargo": cargo,
                     "map_width": SIZE, "map_height": SIZE})
    snapshot["houses"][0, 1] = money
    if pending_queue:
        # The shape the live bridge hands over: one row per factory, the house
        # pointer in column 0 and the types still waiting in columns 4..7.
        fac = np.zeros((1, 8), dtype=np.uint32)
        fac[0, 0] = 0x100
        fac[0, 1] = 0x9000
        fac[0, 2] = 5
        fac[0, 4:8] = tuple(int(t) for t in pending_queue) + (0,) * (
            4 - len(pending_queue))
        snapshot["factories"] = fac
        snapshot["factory_queue"] = fac[:, 4:8].copy()
    if busy_factory:
        # The state build4 env127 lived in from step 100 to its death at 771: one
        # own row, the standing Construction Yard object in column 1, progress and
        # flags set, and nothing at all waiting in columns 4..7.
        fac = np.zeros((1, 8), dtype=np.uint32)
        fac[0, 0] = 0x100
        fac[0, 1] = 0x1000 + BUILDING_TYPES[0]
        fac[0, 2] = 54
        fac[0, 3] = 2
        snapshot["factories"] = fac
        snapshot["factory_queue"] = fac[:, 4:8].copy()
    def read_map_grid():
        grid = _grid()
        if ore:
            grid["tiberium_value"][10, 10] = 1.0
        for bx, by in blocked_cells:
            grid["passability"][by, bx] = 4
        return grid

    fs.read_map_grid = read_map_grid
    items = [CommanderItem(30, 0x3001, BUILDING_SLOTS[0], 2,
                           QueueKind.BUILDING, 100,
                           is_refinery=True, is_base=True,
                           prerequisites=(-1,))]
    items += [CommanderItem(31 + index, type_ptr, BUILDING_SLOTS[1 + index],
                            index, QueueKind.BUILDING, 400,
                            name=("Allied War Factory"
                                  if war_factory and index == 1 else ""),
                            prerequisites=(-1,))
              for index, type_ptr in enumerate(BUILDING_TYPES[1:])]
    items += [CommanderItem(39, CHEAP_TYPE, 9, 9, QueueKind.VEHICLE, 50,
                            name="Cheap Tank", prerequisites=PREQ),
              CommanderItem(40, GI_TYPE, 3, 4, QueueKind.INFANTRY, 200,
                            name="G.I.", prerequisites=tuple(unit_preq) + PREQ),
              CommanderItem(41, MINER_TYPE, 5, 6, QueueKind.VEHICLE, 1400,
                            name="War Miner", prerequisites=PREQ),
              CommanderItem(42, ENEMY_TYPE, 7, 8, QueueKind.VEHICLE, 800,
                            prerequisites=PREQ),
              # rulesmd [AMCV]: Cost 3000, DeploysInto=GACNST, deployable.  The
              # only catalog entry that can put a Construction Yard on the map.
              CommanderItem(43, MCV_TYPE, 14, 15, QueueKind.VEHICLE, 3000,
                            name="Allied Construction Vehicle",
                            prerequisites=mcv_preq),
              CommanderItem(44, JUNK_TYPE, 10, 11, QueueKind.VEHICLE, 0,
                            name="Truck", prerequisites=PREQ),
              CommanderItem(45, CIV_TYPE, 12, 13, QueueKind.INFANTRY, 10,
                            name="Civilian"),
              # A role building that does not stand yet, and a wall cheaper than
              # it: price alone always picks the wall.
              CommanderItem(46, 0x3030, 7, 3, QueueKind.BUILDING, 800,
                             name="Test Power Plant", prerequisites=PREQ),
              CommanderItem(47, 0x3031, 8, 3, QueueKind.BUILDING, 25,
                             name="Test Wall", prerequisites=PREQ),
              CommanderItem(48, YARD_TYPE, 15, 16, QueueKind.BUILDING, 3000,
                             name="Enemy Construction Yard",
                             prerequisites=(-1,))]
    if dog_item:
        items.append(CommanderItem(49, DOG_TYPE, 16, 17, QueueKind.INFANTRY,
                                   200, name="Attack Dog",
                                   prerequisites=PREQ))
    if defense_item:
        # rulesmd [GAPILL]: Cost 500, TechLevel 1, Prerequisite=Barracks+ConYard.
        items.append(CommanderItem(50, DEFENSE_TYPE, 17, 18,
                                   QueueKind.BUILDING, 500,
                                   name=defense_name, prerequisites=PREQ))
    if tech_items:
        # rulesmd [GAAIRC] Cost 1000 / Power -50 / Prerequisite=GAREFN,GACNST and
        # [GATECH] Cost 2000 / Power -100 / Prerequisite=GAWEAP,RADAR,GACNST --
        # the RADAR group's Allied member is the Airforce Command, so the lab is
        # only offered once the HQ stands.
        items.append(CommanderItem(51, TECH_HQ_TYPE, 19, 20,
                                   QueueKind.BUILDING, 1000,
                                   name="Allied Airforce Command Headquarters",
                                   prerequisites=PREQ))
        items.append(CommanderItem(52, TECH_LAB_TYPE, 21, 22,
                                   QueueKind.BUILDING, 2000,
                                   name="Allied Battle Lab", prerequisites=PREQ))
    if prism:
        # rulesmd [SREF] Cost 1200, Weapon1=[Comet] Damage 100 / ROF 10 / Range 10.
        items.append(CommanderItem(53, PRISM_TYPE, 23, 23, QueueKind.VEHICLE,
                                   1200, name="Prism Tank", prerequisites=PREQ))
    if guardian:
        # rulesmd [GGI] Cost 400, built at the Barracks.  The one scored infantry
        # entry in the table, so it is what a rule that keeps the infantry queue
        # fed can actually buy.
        items.append(CommanderItem(55, GUARDIAN_TYPE, 26, 27,
                                   QueueKind.INFANTRY, 400,
                                   name="Guardian GI", prerequisites=PREQ))
    if power_plant:
        items.append(CommanderItem(56, POWER_TYPE, 28, 29,
                                   QueueKind.BUILDING, 800,
                                   name="Allied Power Plant",
                                   prerequisites=PREQ))
    if enemy_buildings:
        # rulesmd [TESLA] "Soviet Tesla Coil": Cost 1500 and it shoots back --
        # the thing the credit gate on visible *units* alone cannot see.
        items.append(CommanderItem(54, TESLA_TYPE, 24, 24,
                                   QueueKind.BUILDING, 1500,
                                   name="Soviet Tesla Coil", prerequisites=PREQ))
    if soft_buildings:
        # A real catalogue row for the soft cluster: cost and prerequisite make
        # it a player type (`_player_type_pointers`), and the rules table
        # supplies cost 2000 / is_base_defense False.
        items.append(CommanderItem(62, SOFT_TYPE, 40, 41,
                                   QueueKind.BUILDING, 2000,
                                   name="Allied Ore Refinery",
                                   prerequisites=(-1,)))
    if aa_item or standing_aa:
        # rulesmd [NASAM] Cost 1000 / Power -50 / TechLevel 4, projectile
        # [AAHeatSeeker] AA=yes AG=no: it can only ever shoot aircraft.
        items.append(CommanderItem(57, PATRIOT_TYPE, 30, 31,
                                   QueueKind.BUILDING, 1000,
                                   name="Allied Patriot Missile",
                                   prerequisites=PREQ))
    if prism_item:
        # rulesmd [ATESLA] Cost 1500 / Power -75 / TechLevel 6, and its only
        # building prerequisite beyond power+yard is RADAR (the Airforce HQ) --
        # no Battle Lab anywhere in the chain.
        items.append(CommanderItem(58, PRISM_TOWER_TYPE, 32, 33,
                                   QueueKind.BUILDING, 1500,
                                   name="Allied Prism Cannon",
                                   prerequisites=PREQ))
    if enemy_air:
        items.append(CommanderItem(59, AIR_TYPE, 34, 35, QueueKind.VEHICLE,
                                   2000, name="Kirov Airship",
                                   prerequisites=PREQ))
    if heavy_enemy:
        items.append(CommanderItem(60, HEAVY_TYPE, 36, 37, QueueKind.VEHICLE,
                                   1750, name="Apocalypse",
                                   prerequisites=PREQ))
    if flak_item:
        # rulesmd [HTK] "Soviet Flak Track": primary has no AA=, the secondary
        # flak gun does (35 damage).  Its name is NOT in AA_MOBILE_NAMES, so a
        # name-driven picker cannot see it at all.
        items.append(CommanderItem(61, FLAK_TRACK_TYPE, 38, 39,
                                   QueueKind.VEHICLE, 500,
                                   name="Flak Track",
                                   prerequisites=PREQ))
    adapter = NativeCommanderAdapter(
        fs, items=items,
        type_kinds={GI_TYPE: QueueKind.INFANTRY,
                    MINER_TYPE: QueueKind.VEHICLE,
                    MCV_TYPE: QueueKind.VEHICLE,
                    ENEMY_TYPE: QueueKind.VEHICLE,
                    YARD_TYPE: QueueKind.BUILDING,
                    CIV_TYPE: QueueKind.INFANTRY,
                    CHEAP_TYPE: QueueKind.VEHICLE,
                    JUNK_TYPE: QueueKind.VEHICLE,
                    DOG_TYPE: QueueKind.INFANTRY,
                    DEFENSE_TYPE: QueueKind.BUILDING,
                    PATRIOT_TYPE: QueueKind.BUILDING,
                    PRISM_TOWER_TYPE: QueueKind.BUILDING,
                    AIR_TYPE: QueueKind.VEHICLE,
                    HEAVY_TYPE: QueueKind.VEHICLE,
                    GUARDIAN_TYPE: QueueKind.INFANTRY,
                    FLAK_TRACK_TYPE: QueueKind.VEHICLE,
                    POWER_TYPE: QueueKind.BUILDING,
                    **{type_ptr: QueueKind.BUILDING
                       for type_ptr in BUILDING_TYPES}},
        base_cell=(2, 2),
        deployable_names=["G.I.", "Allied Construction Vehicle"],
        prerequisite_map=pmap)
    adapter.observe()
    return adapter, miner_slot


def main() -> int:
    assert _harvester_capacity().get("War Miner") == 40.0
    assert N_GI + 1 >= 8

    # cargo > 0 alone is not a reason to interrupt the army: the register is
    # nonzero the moment the first ounce is taken.
    adapter, miner = build(cargo_value=LOADED_FRACTION * 40.0 - 1.0)
    assert not _loaded_miner_slots(adapter)
    assert (int(choose_teacher_action(adapter).action.mode)
            != int(CommandMode.RETURN))

    # Neither is a miner already on the return mission.
    adapter, miner = build(cargo_value=39.0, mission=NATIVE_MISSION_RETURN)
    assert not _loaded_miner_slots(adapter)
    assert (int(choose_teacher_action(adapter).action.mode)
            != int(CommandMode.RETURN))

    # Neutral props are not enemies.  The SHM house table only fills the own
    # row, so the name filter cannot identify Neutral; a civilian that stands
    # closer to the base than the real contact used to become the ATTACK
    # target (build6 env1: 66 "enemies" at step 0, none of them the Computer).
    adapter, _ = build(civilian=True)
    targets = _enemy_targets(adapter)
    types = {int(adapter._objects[slot, 1]) for slot in targets}
    assert ENEMY_TYPE in types, targets
    assert CIV_TYPE not in types, targets

    # Harvesters first, then soft structures, then defences, then units.
    # target7 fed the whole army into units while enemy_bld rose 13 -> 38;
    # target8 tiered the Construction Yard first and stalled 7.8 cells out
    # (probe1), while probe2 reached a front sentry gun at 1.0 cells and took
    # it 400 -> 107.  target16 then spent 227 presses and 76 units to destroy
    # zero structures while the AI's miners funded 81 units and the repairs
    # that undid the damage, so a discovered miner now outranks every structure
    # and the structures still outrank mobile units.  Inside a tier, distance
    # from the army decides, so the front falls first.
    adapter, _ = build(enemy_cell=(30, 30), enemy_yard=True,
                       near_building=(12, 12))
    by_type = {int(adapter._objects[s, 1]): s for s in adapter.target_slots}
    yard, contact = by_type[YARD_TYPE], by_type[ENEMY_TYPE]
    near = by_type[BUILDING_TYPES[1]]
    assert _attack_priority(adapter, yard)[0] == 1
    assert _attack_priority(adapter, contact)[0] == 3
    assert _attack_priority(adapter, near)[0] == _attack_priority(adapter,
                                                                 yard)[0]
    assert _attack_priority(adapter, near)[1] < _attack_priority(adapter,
                                                                 yard)[1]
    assert min(adapter.target_slots,
               key=lambda s: _attack_priority(adapter, s)) == near
    assert yard in _enemy_targets(adapter)

    # No order may reach a harvester, at any cargo level and any mission word.
    # The engine drives walk-to-ore / load / drive-to-refinery / sell itself, and
    # every order we added pulled the vehicle out of that loop -- measured
    # 2026-10-21: 428 RETURNs with cargo unchanged for 1000 decisions, 126 of 300
    # decisions pressing HARVEST on holds already full at 20.0, and a DEFEND on a
    # group that expanded to VEHICLES parking the only miner on mission 2 with
    # money flat at 9100 for 450 decisions.
    for cargo in (0.0, LOADED_FRACTION * 40.0, 30.0, 40.0):
        for mission in (0, NATIVE_MISSION_HARVEST, NATIVE_MISSION_RETURN, 5, 16):
            adapter, miner = build(cargo_value=cargo, mission=mission,
                                   enemy_discovered=False, ore=True)
            decision = choose_teacher_action(adapter)
            assert int(decision.action.mode) not in (int(CommandMode.HARVEST),
                                                     int(CommandMode.RETURN)), \
                (cargo, mission, decision)

    # And the refusal lives in the adapter, not in each rule set, so a learner
    # cannot press its way back in: an order aimed at the harvester slot selects
    # nothing, while a group order just loses the harvester and still reaches the
    # army.
    adapter, miner = build(cargo_value=0.0, enemy_discovered=False, ore=True)
    assert adapter._select_units(
        CommanderAction(mode=CommandMode.HARVEST, group=GroupMode.SLOT,
                        unit_slot=miner)) == []
    picked = adapter._select_units(
        CommanderAction(mode=CommandMode.MOVE, group=GroupMode.ALL))
    assert picked and miner not in picked
    result = adapter.translate(
        CommanderAction(mode=CommandMode.HARVEST, group=GroupMode.SLOT,
                        unit_slot=miner), generation=adapter.generation)
    assert not result["ok"], result

    # Income has to become an army.  Eight standing units used to silence the
    # only production rule, and the teacher then died holding 10200 credits.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "produce-reinvest", decision
    assert int(decision.action.mode) == int(CommandMode.PRODUCE)
    assert int(decision.action.item_id) == 40
    adapter, miner = build(enemy_discovered=False, ore=True, money=0)
    assert not choose_teacher_action(adapter).reason.startswith("produce")

    # An order that has not been paid for yet is invisible in the bank: the
    # engine charges a queued type at delivery, so buildtrace env1 (2026-10-22)
    # pressed IFV on 584 of 1000 decisions and nothing in the legality path could
    # see the 583 unpaid orders.  The factory queue columns are the only record.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, pending_queue=(GI_TYPE,))
    assert not adapter.mask["item_id"][40]
    assert adapter._already_producing(adapter.items[40])

    # And the queue takes the money with it: 1400 promised of a 1500 bank leaves
    # 100, which buys the 50-credit tank and not the 200-credit soldier.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=1500, pending_queue=(MINER_TYPE,))
    assert not adapter.mask["item_id"][40]
    assert adapter.mask["item_id"][39]

    # Which item to press is a search order, not an id order: a refused press
    # costs the probe 20 decisions, and the cheaper vehicle sitting at the lower
    # id would otherwise spend the whole episode in front of the infantry.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    assert adapter.mask["item_id"][39]
    decision = choose_teacher_action(adapter)
    assert int(decision.action.item_id) == 40, decision

    # Saved money buys armour: the bank mob1 env2 sat on (12700 -> 16700 with 30
    # infantry standing) has to convert into vehicles, so above the tier the
    # search starts at the vehicle ranks.  The miner cap is filled here, because
    # income still outranks armour while a harvester seat is open.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=VEHICLE_TIER, extra_miners=MINER_CAP - 1)
    decision = choose_teacher_action(adapter)
    assert int(decision.action.item_id) == 39, decision

    # A negative TechLevel is a dead button the mask still offers.  target10 env3
    # (2026-10-22) pressed [HOWI] Howitzer 181 times in one episode -- 750 a
    # press, TechLevel=-1, zero deliveries -- while GI and IFV were the only
    # units that ever left a factory.  rulesmd carries the field, so it has to be
    # read before the press is spent.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    adapter.items[39] = replace(adapter.items[39], name="Howitzer")
    adapter.observe()
    assert _unbuildable(adapter.items[39])
    assert not _unbuildable(adapter.items[40])
    assert int(_first_item(adapter, building=False)) == 40

    # The other dead button is stolen tech.  `RequiresStolenSovietTech` only
    # unlocks through the enemy's tech building, and the mask reads only
    # prerequisites and cost: target11 (2026-10-22) pressed Chrono Ivan 401
    # times in env5 / 343 in env1 / 279 in env3 for zero deliveries, and each
    # pending press blocked every expansion order behind it.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    adapter.items[40] = replace(adapter.items[40], name="Chrono Ivan")
    adapter.observe()
    assert _unbuildable(adapter.items[40])
    pick = _first_item(adapter, building=False)
    assert pick is not None and int(pick) != 40, pick

    # Income buys income: the miner probe (2026-10-22) shows a bought harvester
    # mining by itself, so once the reserve covers it the 1400-credit second miner
    # outranks any tank.  MINER_CAP still stops there, because a harvester the
    # execution layer may never order is not an army unit.
    adapter, miner = build(enemy_discovered=False, ore=True, money=4000)
    assert int(_miner_count(adapter)) == 1
    assert int(_first_item(adapter, building=False)) == 41
    adapter, miner = build(enemy_discovered=False, ore=True, money=4000,
                           extra_miners=MINER_CAP - 1)
    assert int(_miner_count(adapter)) == MINER_CAP
    assert int(_first_item(adapter, building=False)) != 41

    # Cheapest and cost>0 is still not enough: the eight confirm4 episodes spent
    # 200 decisions each on Civilian / Technician / Animal Cow / Animal
    # Alligator / Vladimir / General Pentagon / President -- all infantry, all
    # cheap, all types rulesmd gives a Cost but no Prerequisite, so no factory
    # can make any of them.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    assert not adapter.mask["item_id"][45]
    assert not adapter.mask["item_id"][44]
    decision = choose_teacher_action(adapter)
    assert int(decision.action.item_id) == 40, decision

    # With the combat queues full, the leftover bank buys income instead of
    # nothing: War Miner (41) is the only useful entry the mask still offers
    # (43 is the rescue vehicle, 44 a zero-cost Truck), and a bought harvester
    # mines by itself.  MINER_CAP is what stops this from becoming a miner army.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=VEHICLE_TIER,
                           queued=(GI_TYPE, CHEAP_TYPE, ENEMY_TYPE))
    decision = choose_teacher_action(adapter)
    assert decision.reason.startswith("produce"), decision
    assert int(decision.action.item_id) == 41, decision

    # An order already in the queue reads as a success to the caller
    # (ok=True, commands=0), so a gate that ignores it never clears: econfix1
    # recorded 6643 labels and every one was `produce-reinvest` for the same
    # item.  A queued type has to move the teacher on to the next item.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, queued=(GI_TYPE,))
    decision = choose_teacher_action(adapter)
    assert decision.reason.startswith("produce"), decision
    assert int(decision.action.item_id) != 40, decision
    result = adapter.translate(decision.action, generation=adapter.generation)
    assert result["commands"] == 1, result

    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE,
                           queued=(GI_TYPE, CHEAP_TYPE, MINER_TYPE,
                                   ENEMY_TYPE))
    decision = choose_teacher_action(adapter)
    assert int(decision.action.mode) != int(CommandMode.PRODUCE), decision

    # Prerequisites the library already resolves: a positive entry is a
    # [BuildingTypes] slot I must own, a negative one is a group (factory,
    # barracks, ...) from the engine's own PrerequisiteGroups.  The numbers are
    # not type pointers -- matching them against the pointers of my objects
    # rejected the entire catalog and left confirm5 with legal=0.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, unit_preq=(99,))
    assert not adapter.mask["item_id"][40]
    assert int(choose_teacher_action(adapter).action.item_id) != 40
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, unit_preq=(0x3020,))
    assert not adapter.mask["item_id"][40]
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, unit_preq=(-2,),
                           pmap={-2: {0x7777}})
    assert not adapter.mask["item_id"][40]
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, unit_preq=(-2,),
                           pmap={-2: {BARRACKS_SLOT}})
    assert adapter.mask["item_id"][40]
    # Whether the group lists carry slots or pointers is undocumented, so both
    # have to resolve -- one of them is what the batch is bet on.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, unit_preq=(-2,),
                           pmap={-2: {0x3020}})
    assert adapter.mask["item_id"][40]
    accepted, rejected, owned = adapter.legality_debug()
    assert {int(line.split(":")[0]) for line in owned} == {1, 5, 6}, owned

    # Base growth is ordered by the engine's own prerequisite roles, never by
    # price: after a barracks the cheapest legal building is a 25 wall, and an
    # opening that buys walls never reaches a war factory.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE,
                           pmap={-1: {7}, -3: {5}, -2: {6}, -6: {1}})
    assert _first_item(adapter, building=True) == 47
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-role", decision
    assert int(decision.action.item_id) == 46, decision
    # Every role already stands, so the same state falls through to units.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE,
                           pmap={-1: {1}, -3: {5}, -2: {6}})
    decision = choose_teacher_action(adapter)
    assert decision.reason.startswith("produce"), decision
    assert int(decision.action.item_id) == 40, decision

    # An order the ring took but the engine never acts on has to cost the item
    # its mask slot.  The probe match pressed Allied Construction Vehicle on
    # every one of 1500 decisions: money only rose, nothing reached limbo, and
    # every press still reported success.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, busy_factory=True)
    pressed = choose_teacher_action(adapter)
    assert int(pressed.action.mode) == int(CommandMode.PRODUCE), pressed
    adapter.translate(pressed.action, generation=adapter.generation)
    for _ in range(PRODUCE_PROBE_DECISIONS * PRODUCE_PROBE_FAILS + 6):
        adapter.observe()
    dead = int(pressed.action.item_id)
    assert dead in adapter.illegal_items, adapter.illegal_items
    assert not adapter.mask["item_id"][dead]
    assert int(choose_teacher_action(adapter).action.item_id) != dead

    # The same order with the money actually falling stays legal.  Both banks
    # sit above the armour tier so the falling edge cannot move the search to a
    # different kind and be read as a dropped item, and both stay high enough to
    # clear the miner's own reserve, because at 5000 the order under test is the
    # 1400-credit harvester.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=VEHICLE_TIER + 2000)
    pressed = choose_teacher_action(adapter)
    adapter.translate(pressed.action, generation=adapter.generation)
    adapter.snapshot["houses"][0, 1] = VEHICLE_TIER + 1500
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert int(pressed.action.item_id) not in adapter.illegal_items
    assert int(choose_teacher_action(adapter).action.item_id) == \
        int(pressed.action.item_id)

    # A credit drop belongs to the order that caused it.  target11's Chrono Ivan
    # probe was cleared by every other purchase's delivery, so the one window
    # that could have banned the dead button never closed.  Another press inside
    # the window has to invalidate the money signal.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=VEHICLE_TIER + 2000, busy_factory=True)
    pressed = choose_teacher_action(adapter)
    adapter.translate(pressed.action, generation=adapter.generation)
    adapter._press_seq += 1
    adapter.snapshot["houses"][0, 1] = VEHICLE_TIER + 1500
    for _ in range(PRODUCE_PROBE_DECISIONS * PRODUCE_PROBE_FAILS + 6):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert int(pressed.action.item_id) in adapter.illegal_items

    # Structures are never blacklisted by a quiet credit window: they are paid
    # in instalments, income can hide them, and the construction yard has no
    # factory-queue row.  target11 banned Allied Ore Refinery / War Factory /
    # Service Depot this way (money0 11445 -> money 11505) and then could not
    # rebuild the razed refinery or factory for the rest of the match.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE)
    building = next(item for item in adapter.items.values()
                    if int(item.kind) == int(QueueKind.BUILDING))
    adapter._arm_produce_probe(building)
    for _ in range(PRODUCE_PROBE_DECISIONS * PRODUCE_PROBE_FAILS + 2):
        adapter.snapshot["houses"][0, 1] = INVEST_RESERVE + 500
        adapter.observe()
    assert int(building.item_id) not in adapter.illegal_items

    # Purchases are ordered by the damage they do to what the enemy fields, not
    # by price.  rulesmd's `Verses` row is indexed by armour column and the gap
    # is total: Attack Dog reads `1,1,1,0,0,0,...` -- zero against light, medium,
    # heavy, steel -- and the `WEEDGUY` paragraph the extractor calls "Hack to
    # make MultiMissile work! Don't change data!" declares no Damage at all, yet
    # costs 300 and passed the prerequisite filter.  Price order bought 30 of it
    # and a dog army into the fight guard1 env2 lost: `army_near=77` at step 1450
    # with the raid on the buildings, 36 units left at step 1500.
    adapter, _ = build(money=VEHICLE_TIER + 5000, ore=True,
                       extra_miners=MINER_CAP - 1, dog_item=True,
                       dogs=DOG_CAP)
    assert _enemy_armor(adapter) == ANTI_ARMOR_FALLBACK
    adapter.items[42] = replace(adapter.items[42], name="Rhino Heavy Tank")
    adapter.items[39] = replace(adapter.items[39], name="Attack Dog")
    adapter.items[40] = replace(adapter.items[40],
                                name="ZZZ Chem Spray Infantry")
    adapter.observe()
    # The fixture's contact shares its type pointer with catalog item 42, so
    # naming that item names the enemy: armour now.
    assert _enemy_armor(adapter) == 5
    assert _combat_score(adapter, adapter.items[39], 5) == 0.0
    assert _combat_score(adapter, adapter.items[40], 5) == -1.0
    assert int(_first_item(adapter, building=False)) == 42

    # One heavy contact outweighs an infantry contact.  target14 env1 ep1
    # (2026-10-22) lost 21 of 39 GI to a wave the modal rule scored as
    # "infantry" because conscripts tied or outnumbered the tanks; a tie breaks
    # to the lower armour column, so one GI beside one Rhino read 0 on the old
    # rule and reads 5 now.
    heavy, _ = build(enemy_cell=(8, 8), second_enemy=GI_TYPE)
    heavy.items[40] = replace(heavy.items[40], name="GI")
    heavy.items[42] = replace(heavy.items[42], name="Rhino Heavy Tank")
    heavy.observe()
    assert _enemy_armor(heavy) == 5
    # The gate weighs the two armies in credits: the GI and the Rhino are two
    # heads worth 1100.  Seven GIs are 1400 and clear the floor, but not the
    # ratio; the old headcount gate read 7 vs 2 and attacked.
    assert _force_value(heavy, _enemy_targets(heavy)) == 200 + 900
    assert _enemy_heavy_seen(heavy)

    # The bank has to survive the infantry drain.  target15 env3 ep1 ran four
    # miners in their own cycle at money=291 and still finished holding 10150,
    # because produce-reinvest opens at 400 and _first_item can only answer
    # with what 400 buys -- the 700-credit Grizzly was never legal for one
    # decision.  With a heavy contact and a standing War Factory, a thin bank
    # buys nothing and the 900-credit bank buys the tank, not the GI.
    saved, _ = build(enemy_cell=(8, 8), money=500, second_enemy=GI_TYPE)
    saved.items[42] = replace(saved.items[42], name="Rhino Heavy Tank",
                              cost=2000)
    saved.items[39] = replace(saved.items[39], name="Grizzly Battle Tank",
                              cost=700)
    saved.items[32] = replace(saved.items[32], name="Allied War Factory")
    saved.observe()
    assert _enemy_heavy_seen(saved) and _war_factory_stands(saved)
    assert _first_item(saved, building=False) is None
    rich, _ = build(enemy_cell=(8, 8), money=900, second_enemy=GI_TYPE)
    rich.items[42] = replace(rich.items[42], name="Rhino Heavy Tank",
                             cost=2000)
    rich.items[39] = replace(rich.items[39], name="Grizzly Battle Tank",
                             cost=700)
    rich.items[32] = replace(rich.items[32], name="Allied War Factory")
    rich.observe()
    assert int(_first_item(rich, building=False)) == 39

    # The save is only worth it while the vehicle factory stands: with the War
    # Factory gone the Grizzly is unreachable, so the old infantry purchases
    # have to continue or the army freezes while the base is razed.
    razed, _ = build(enemy_cell=(8, 8), money=500, second_enemy=GI_TYPE)
    razed.items[42] = replace(razed.items[42], name="Rhino Heavy Tank",
                              cost=2000)
    razed.observe()
    assert _enemy_heavy_seen(razed) and not _war_factory_stands(razed)
    assert int(_first_item(razed, building=False)) == 40

    # Medium armour is an enemy War Miner, not a reason to hold 700 credits.
    miner_only, _ = build(enemy_cell=(8, 8), money=500)
    miner_only.items[42] = replace(miner_only.items[42], name="War Miner")
    miner_only.items[32] = replace(miner_only.items[32],
                                   name="Allied War Factory")
    miner_only.observe()
    assert not _enemy_heavy_seen(miner_only)
    assert int(_first_item(miner_only, building=False)) == 40

    # Flip the contact to foot soldiers.  The dog's 30/3 does beat the GI's
    # 15/2 on raw dps against infantry -- which is exactly why the old scorer
    # bought ten of them -- but a building takes zero from it, so the armour
    # purchase wins now.
    adapter.items[42] = replace(adapter.items[42], name="GI")
    adapter.observe()
    assert _enemy_armor(adapter) == 0
    assert int(_first_item(adapter, building=False)) == 42

    # The dog is a picket, not an army unit: at most two, only early, never in
    # an assault group.  User ruling 2026-10-22 -- it is fast, so two of them
    # scout the map and answer an engineer walking into the base; nothing more.
    adapter, _ = build(dog_item=True, money=INVEST_RESERVE)
    dog = next(item_id for item_id, item in adapter.items.items()
               if item.name == "Attack Dog")
    assert _dog_count(adapter) == 0
    assert int(_first_dog(adapter)) == dog
    assert int(_first_item(adapter, building=False)) == dog

    adapter, _ = build(dog_item=True, dogs=DOG_CAP - 1, money=INVEST_RESERVE)
    assert _dog_count(adapter) == DOG_CAP - 1
    assert int(_first_dog(adapter)) == dog
    assert int(_first_item(adapter, building=False)) == dog

    adapter, _ = build(dog_item=True, dogs=DOG_CAP, money=INVEST_RESERVE)
    assert _dog_count(adapter) == DOG_CAP
    assert _first_dog(adapter) is None
    assert int(_first_item(adapter, building=False) or -1) != dog

    # Past the early window the picket is never restocked.
    adapter, _ = build(dog_item=True, money=INVEST_RESERVE)
    adapter.snapshot["frame"] = DOG_EARLY_FRAME + 1
    adapter.observe()
    assert _first_dog(adapter) is None

    # The cap is on presses as well as on live dogs.  target9 (2026-10-22)
    # pressed one dog 181-247 times per episode while the engine refused every
    # order -- queue columns zero, own limbo zero -- so a live count could never
    # engage: there was nothing standing to count.  Two accepted presses stop
    # both the teacher rule and the adapter, and a third is refused outright.
    adapter, _ = build(dog_item=True, money=INVEST_RESERVE)
    dog_action = CommanderAction(mode=CommandMode.PRODUCE, item_id=dog)
    for _ in range(DOG_PRESS_CAP):
        adapter._pending_press = None
        result = adapter.translate(dog_action, generation=adapter.generation)
        assert result["commands"] == 1, result
    adapter._pending_press = None
    assert adapter.dog_presses == DOG_PRESS_CAP
    assert _first_dog(adapter) is None
    result = adapter.translate(dog_action, generation=adapter.generation)
    assert not result["ok"] and result["reason"] == "dog-cap", result

    # And the assault group never takes one along: zero damage to every vehicle
    # armour means the dog neither kills nor soaks anything the attack needs.
    adapter, _ = build(dog_item=True, dogs=1, money=INVEST_RESERVE)
    dog_slots = [s for s in adapter.mobile_slots
                 if int(adapter._objects[s, 1]) == DOG_TYPE]
    assert dog_slots
    picked = adapter._select_units(
        CommanderAction(mode=CommandMode.ATTACK, group=GroupMode.ALL))
    assert picked and not set(dog_slots) & set(picked), (dog_slots, picked)

    # The floor is what separates a soldier from a support type: every engineer in
    # rulesmd is damage=1 / cooldown=2 (0.56 effective DPS at any armour), and
    # place1 env1 bought 64 of them out of 171 reinvest labels once the useful
    # orders were in the queue -- the relative bar could not stop that because one
    # legal 400-damage type raised it above the tanks too.
    adapter.items[41] = replace(adapter.items[41], name="Soviet Engineer")
    adapter.observe()
    assert _combat_score(adapter, adapter.items[41], 0) < MIN_PURCHASE_DPS
    adapter.mask["item_id"][39] = 0
    adapter.mask["item_id"][42] = 0
    assert int(_first_item(adapter, building=False) or -1) != 41

    # DEPLOY is recovery-only: no press may drive a soldier *into* the pose.
    # The posture rule this replaced demanded a pure infantry group, so a mixed
    # squad -- what any squad becomes the moment one soldier dies or a
    # replacement arrives -- satisfied neither of the pair and stayed frozen:
    # dagger_nom_env1 measured 18 of 22 units locked in the deploy pose from
    # decision 400 to 2170, unable to answer the 43 defend-base presses that
    # followed, while the Con Yard fell at 800 and the War Factory at 1000.
    adapter, miner = build(enemy_cell=(4, 4))
    decision = choose_teacher_action(adapter)
    assert int(decision.action.mode) != int(CommandMode.DEPLOY), decision

    # A mixed squad can still be stood up, one slot per press.
    adapter, miner = build(mixed=True, enemy_cell=(4, 4))
    down = [s for s in adapter.deployed_slots if s in adapter.deploy_slots]
    assert len(down) == 1 and len(adapter.deploy_ready_slots) >= 2, down
    decision = choose_teacher_action(adapter)
    assert decision.reason == "stand-up-deployed", decision
    assert bool(decision.action.mode == int(CommandMode.DEPLOY) and
                decision.action.group == int(GroupMode.SLOT) and
                int(decision.action.unit_slot) == down[0])
    result = adapter.translate(decision.action, generation=adapter.generation)
    assert result["ok"], result

    # The press is in flight: the bit has not landed yet, so a teacher that
    # reads "still down" and presses again cancels its own order.
    assert not adapter.deploy_settled
    assert int(choose_teacher_action(adapter).action.mode) != \
        int(CommandMode.DEPLOY)
    adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 400
    adapter.observe()
    assert adapter.deploy_settled

    adapter, miner = build(deployed=True, enemy_cell=None)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "stand-up-deployed", decision
    assert bool(decision.action.mode == int(CommandMode.DEPLOY) and
                decision.action.group == int(GroupMode.SLOT))
    result = adapter.translate(decision.action, generation=adapter.generation)
    assert result["ok"], result

    # Deploy posture (round-26, user-approved): while a raider is inside the ring
    # and no push is allowed, standing GIs may dig in.  Off by default, never the
    # last standing soldier, never during a push, and never past the hold cap.
    import env.commander_teacher as teacher
    assert teacher.DEPLOY_POSTURE is False
    post, _ = build(enemy_cell=(8, 8), money=0)
    threat = [s for s in post.target_slots
              if int(post._objects[s, 1]) == ENEMY_TYPE]
    assert threat
    assert _deploy_posture_press(post, post.mask, threat, False, False) is None
    teacher.DEPLOY_POSTURE = True
    try:
        slot = _deploy_posture_press(post, post.mask, threat, False, False)
        assert slot is not None and slot in post.mobile_slots, slot
        assert _is_infantry(post, slot) and slot in post.deploy_slots, slot
        assert _deploy_posture_press(post, post.mask, threat, True,
                                     False) is None
        assert _deploy_posture_press(post, post.mask, threat, False,
                                     True) is None
        lone, _ = build(gi=1, enemy_cell=(8, 8), money=0)
        assert _deploy_posture_press(lone, lone.mask, threat, False,
                                     False) is None
        post._teacher_down_streak = teacher.DEPLOY_MAX_HOLD
        assert _deploy_posture_press(post, post.mask, threat, False,
                                     False) is None
        post._teacher_down_streak = 0
        # End to end: the posture is the press the teacher emits, ahead of the
        # attack-raider rule it would otherwise answer with.
        decision = choose_teacher_action(post)
        assert decision.reason == "deploy-posture", decision
        assert int(decision.action.mode) == int(CommandMode.DEPLOY)
        assert int(decision.action.group) == int(GroupMode.SLOT)
        assert int(decision.action.unit_slot) == slot
        # A dug-in squad is left alone: no stand-up, no walk into the raider.
        dug, _ = build(deployed=True, enemy_cell=(8, 8), money=0)
        held_dug = choose_teacher_action(dug)
        assert held_dug.reason != "stand-up-deployed", held_dug
        assert int(held_dug.action.mode) not in (
            int(CommandMode.ATTACK), int(CommandMode.DEFEND)), held_dug
    finally:
        teacher.DEPLOY_POSTURE = False

    # Insurance can only be bought while the yard still stands, and the vehicle's
    # own prerequisite slots name what that is: [AMCV] asks for GAWEAP + GADEPT
    # (Allied Service Depot, 800).  dagger_nom_env1 owned Power Plant, Refinery,
    # Barracks and War Factory but no depot, so the vehicle stayed masked for all
    # 2174 decisions and the yard's death at 800 was already terminal.
    #
    # It is not an opening move.  watch1 env3 (2026-10-25) stood a War Factory
    # from decision 0, so the old rule made the depot the first structure of the
    # match and the Airforce HQ did not land until 950; the depot now waits for
    # the radar and for a bank that leaves the army reserve alone.
    adapter, miner = build(money=2500, mcv_preq=(BARRACKS_SLOT, 7),
                           tech_items=True, tech_hq=True, tech_lab=True,
                           war_factory=True, enemy_cell=None)
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-rescue-insurance", decision
    assert int(decision.action.item_id) == 46, decision

    # Radar but no Battle Lab: still not the depot's turn.  r34 (2026-10-25)
    # pressed the depot at 542-650 in all three arms, 400-600 decisions before
    # the lab at 974-1500, because 800+reserve cleared the bank before
    # 2000+reserve did.  The user's order is radar -> lab -> depot.
    adapter, miner = build(money=2500, mcv_preq=(BARRACKS_SLOT, 7),
                           tech_items=True, tech_hq=True, war_factory=True,
                           enemy_cell=None)
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert choose_teacher_action(adapter).reason != "build-rescue-insurance"

    # No radar: the economy and the siege line come first, whatever the bank.
    adapter, miner = build(money=2500, mcv_preq=(BARRACKS_SLOT, 7),
                           tech_items=True, war_factory=True, enemy_cell=None)
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert choose_teacher_action(adapter).reason != "build-rescue-insurance"

    # Radar standing but the bank cannot keep the army reserve: still not yet.
    adapter, miner = build(money=2299, mcv_preq=(BARRACKS_SLOT, 7),
                           tech_items=True, tech_hq=True, war_factory=True,
                           enemy_cell=None)
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert choose_teacher_action(adapter).reason != "build-rescue-insurance"

    # A lost Construction Yard is the one thing a match cannot ride out: the
    # yard is TechLevel=-1 in rulesmd so it is never for sale, and with it gone
    # every structure prerequisite fails.  dagger_nom_env1 read legal=0 with
    # 18700 in the bank from decision 1000 to 2174.  The rescue therefore has to
    # outrank buying infantry, and the only catalog route back is [AMCV] ->
    # DeploysInto=GACNST.
    adapter, miner = build(no_base=True, money=3000, enemy_cell=None)
    for _ in range(PRODUCE_PROBE_DECISIONS + 2):
        adapter.snapshot["frame"] = int(adapter.snapshot["frame"]) + 10
        adapter.observe()
    assert bool(adapter.mask["item_id"][43]), adapter.mask["item_id"][:50]
    decision = choose_teacher_action(adapter)
    assert decision.reason == "produce-rescue-base", decision
    assert int(decision.action.item_id) == 43, decision

    # ...and once the vehicle is on the map it is deployed, not ordered about.
    adapter, miner = build(no_base=True, mcv=True, money=3000,
                           enemy_cell=None)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "deploy-rescue-base", decision
    assert int(decision.action.mode) == int(CommandMode.DEPLOY)
    result = adapter.translate(decision.action, generation=adapter.generation)
    assert result["ok"], result

    # A match that still owns its yard must never reach either branch, and no
    # press on that path may touch a harvester.
    adapter, miner = build(money=3000, enemy_cell=None)
    assert choose_teacher_action(adapter).reason not in (
        "produce-rescue-base", "deploy-rescue-base")

    # Deployment reads the terrain (user ruling 2026-10-24).  The yard is a 3x3
    # footprint centred on the vehicle's own cell -- probe 2026-10-24 put an MCV
    # at (72,210) and the Construction Yard rose at (71,209) -- and the engine
    # drops the deploy when a cell inside that square is not clear.  A blocked
    # footprint therefore has to walk the vehicle out, not press a dead button.
    adapter, _ = build(no_base=True, mcv=True, money=3000, enemy_cell=None,
                       blocked_cells=((6, 6),))
    mcv_slot = next(s for s in adapter.mobile_slots
                    if int(adapter._objects[s, 1]) == MCV_TYPE)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "move-rescue-base", decision
    assert int(decision.action.mode) == int(CommandMode.MOVE)
    assert int(decision.action.group) == int(GroupMode.SLOT)
    assert int(decision.action.unit_slot) == mcv_slot
    spot = (int(decision.action.target_x), int(decision.action.target_y))
    assert spot != (6, 6)
    assert teacher.DEPLOY_FOOTPRINT == 1
    assert max(abs(spot[0] - 6), abs(spot[1] - 6)) <= teacher.DEPLOY_SPOT_RADIUS
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            assert adapter._passable[spot[1] + dy, spot[0] + dx], (spot, dx, dy)
    # While the vehicle walks, the turn is held: an ALL attack group would
    # otherwise select the vehicle too and drag it off the clear cell.
    walking = choose_teacher_action(adapter)
    assert walking.reason == "rescue-move-wait", walking
    assert int(walking.action.mode) == int(CommandMode.NOOP)

    # The same square is blocked by a friendly unit, not only by terrain: two
    # Grizzlies parked inside it made a live deploy fail (probe 2026-10-24),
    # and their reserved cells count before they arrive.
    adapter, _ = build(no_base=True, mcv=True, money=3000, enemy_cell=None,
                       crowd=((7, 6),))
    mcv_slot = next(s for s in adapter.mobile_slots
                    if int(adapter._objects[s, 1]) == MCV_TYPE)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "move-rescue-base", decision
    spot = (int(decision.action.target_x), int(decision.action.target_y))
    assert (7, 6) not in [(spot[0] + dx, spot[1] + dy)
                          for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

    # Arrival clears the order: standing on the chosen cell with a clear 3x3 is
    # the deploy the rescue exists for.
    adapter._objects[mcv_slot, 3] = spot[0] * 256
    adapter._objects[mcv_slot, 4] = spot[1] * 256
    adapter.observe()
    decision = choose_teacher_action(adapter)
    assert decision.reason == "deploy-rescue-base", decision
    assert int(decision.action.mode) == int(CommandMode.DEPLOY)

    # The toggle does not turn a vehicle into a yard, and pressing it 260 times
    # (build5 env3) only filled the corpus with a dead button.  Each cell gets
    # `RESCUE_DEPLOY_TRIES` presses; after that the vehicle tries another clear
    # cell instead of repeating the same press.
    adapter, miner = build(no_base=True, mcv=True, money=3000, enemy_cell=None)
    mcv_slot = next(s for s in adapter.mobile_slots
                    if int(adapter._objects[s, 1]) == MCV_TYPE)
    for _ in range(RESCUE_DEPLOY_TRIES):
        assert choose_teacher_action(adapter).reason == "deploy-rescue-base"
    rotated = choose_teacher_action(adapter)
    assert rotated.reason == "move-rescue-base", rotated
    assert int(rotated.action.unit_slot) == mcv_slot
    assert (int(rotated.action.target_x),
            int(rotated.action.target_y)) != (6, 6)

    # Nowhere clear to walk to: the rule goes quiet instead of pressing a button
    # no space can accept.  The army rules still get their turn.
    wide = tuple((6 + dx, 6 + dy)
                 for dx in range(-teacher.DEPLOY_SPOT_RADIUS,
                                 teacher.DEPLOY_SPOT_RADIUS + 1)
                 for dy in range(-teacher.DEPLOY_SPOT_RADIUS,
                                 teacher.DEPLOY_SPOT_RADIUS + 1))
    adapter, miner = build(no_base=True, mcv=True, money=3000, enemy_cell=None,
                           blocked_cells=wide)
    packed = choose_teacher_action(adapter)
    assert packed.reason not in ("deploy-rescue-base", "move-rescue-base"), \
        packed

    # A busy yard row hides nothing from the rest of the catalog.  `fac[1]` is the
    # producing building's pointer, not the ordered item's, so the old clause read
    # "progress or flags set on a base row" as *every* structure already being
    # built: build4 env127 went from `fac=1 busy=1 queued=1` at step 100 to BUILD
    # unreachable for its last 322 decisions.
    adapter, miner = build(enemy_discovered=False, ore=True, money=2000,
                           busy_factory=True)
    assert adapter._already_producing(adapter.items[30])
    assert not adapter._already_producing(adapter.items[31])
    assert not adapter._already_producing(adapter.items[32])
    # The one order the queue cannot show yet is the press being probed.
    adapter._pending_press = (31, 2000, PRODUCE_PROBE_DECISIONS,
                              adapter._press_seq,
                              adapter._own_type_count(
                                  adapter.items[31].pointer_self))
    assert adapter._already_producing(adapter.items[31])
    assert not adapter._already_producing(adapter.items[32])

    # Six structures is not a base an army can be built behind.  With all four
    # BUILD_ROLES standing and a healthy bank, the expansion rule has to reach for
    # the second refinery instead of pouring the surplus into infantry.  The
    # power group is given every standing slot so this case is about the second
    # refinery; the second power plant is covered below.
    pmap = {-1: {1, BARRACKS_SLOT, 6}, -3: {BARRACKS_SLOT},
            -6: {BUILDING_SLOTS[0]}, -2: {BUILDING_SLOTS[2]}}
    adapter, miner = build(enemy_discovered=False, ore=True, money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           enemy_cell=None)
    assert int(_army_size(adapter)) >= SCALE_MIN_ARMY
    assert _missing_role_item(adapter) is None
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-scale", decision
    assert int(decision.action.mode) == int(CommandMode.BUILD)
    assert int(decision.action.item_id) == 30, decision
    # A second one is not wanted while the first is still in the queue.
    adapter._pending_press = (30, SPEND_SURPLUS, PRODUCE_PROBE_DECISIONS,
                              adapter._press_seq,
                              adapter._own_type_count(
                                  adapter.items[30].pointer_self))
    assert choose_teacher_action(adapter).reason != "build-scale"
    # Thin army, same bank: the opening must not buy a building before soldiers.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS, pmap=pmap, enemy_cell=None)
    assert int(_army_size(adapter)) < SCALE_MIN_ARMY
    assert choose_teacher_action(adapter).reason != "build-scale"

    # The Computer's first push reaches the base before a second refinery has
    # paid for itself (target12: the yard was gone by decision 700-1350 in every
    # arm).  Two tier-1 emplacements stand between that push and the yard, and
    # they outrank expansion because expansion cannot shoot.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           defense_item=True, enemy_cell=None)
    assert _missing_role_item(adapter) is None
    assert _defense_count(adapter) == 0
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-defense", decision
    assert int(decision.action.item_id) == 50, decision
    assert int(decision.action.mode) == int(CommandMode.BUILD), decision
    # One catalog entry covers both emplacements; the second is asked for while
    # the first is only pending, and neither may be ordered twice.
    adapter._pending_press = (50, SPEND_SURPLUS, PRODUCE_PROBE_DECISIONS,
                              adapter._press_seq,
                              adapter._own_type_count(DEFENSE_TYPE))
    assert choose_teacher_action(adapter).reason != "build-defense"
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           defense_item=True, defenses=1, enemy_cell=None)
    assert _defense_count(adapter) == 1
    assert _defense_item(adapter) == 50
    # target13 built two in every episode and still lost the yard, so two
    # standing is not a line: the rule keeps asking until four cover it.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           defense_item=True, defenses=2, enemy_cell=None)
    assert _defense_count(adapter) == 2
    assert _defense_item(adapter) == 50
    # Four standing: the rule is satisfied and expansion gets its turn back.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           defense_item=True, defenses=4, enemy_cell=None)
    assert _defense_count(adapter) == 4
    assert _defense_item(adapter) is None
    assert choose_teacher_action(adapter).reason == "build-scale"
    # The siege chain is a claim on the bank, not a suggestion.  `_tech_item`
    # runs above `_scale_item`, but expansion only kept 400 back: at 2000-2499
    # credits a refinery won the race against the 2500 the radar needs, which is
    # how watch1 env3 (2026-10-25) reached the Airforce HQ at 950 and the lab
    # never.  With a link missing, expansion leaves TECH_RESERVE behind.
    adapter, miner = build(enemy_discovered=False, ore=True, money=1000,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           enemy_cell=None)
    assert _scale_item(adapter, _army_size(adapter)) is None
    adapter, miner = build(enemy_discovered=False, ore=True, money=1600,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           enemy_cell=None)
    assert _scale_item(adapter, _army_size(adapter)) == 30
    # The reserve is the army's: 500 of a 1000 bank is the emplacement, not the
    # whole budget.  A thin bank must not spend itself on concrete first.
    adapter, miner = build(money=1000, pmap=pmap, defense_item=True,
                           enemy_cell=None)
    assert choose_teacher_action(adapter).reason != "build-defense"
    # Both factions' tier-1 emplacements answer to the same rule.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           defense_item=True, defenses=1,
                           defense_name="Soviet Sentry Gun", enemy_cell=None)
    assert _defense_count(adapter) == 1
    assert _defense_item(adapter) == 50

    # Siege tech line.  target21 (2026-10-22) pushed 44.6 cells out and razed one
    # structure before the army died: infantry cannot take a base, and [Comet] at
    # range 10 outranges [Vulcan]/[Vulcan2] at 5.5.  The only thing missing was
    # the two buildings, so this buys them in chain order and then keeps out of
    # `_first_item`'s way.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           war_factory=True, tech_items=True, enemy_cell=None)
    assert _missing_role_item(adapter) is None
    assert _defense_count(adapter) == 0
    assert _standing_in_group(adapter, adapter._group_slots(-1)) >= TECH_MIN_POWER
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-tech", decision
    assert int(decision.action.item_id) == 51, decision
    assert int(decision.action.mode) == int(CommandMode.BUILD), decision
    # One order per probe window, same as every other build rule.
    adapter._pending_press = (51, SPEND_SURPLUS, PRODUCE_PROBE_DECISIONS,
                              adapter._press_seq,
                              adapter._own_type_count(
                                  adapter.items[51].pointer_self))
    assert choose_teacher_action(adapter).reason != "build-tech"
    adapter._pending_press = None
    # The lab comes only after the HQ: a bank that could afford both still buys
    # one building per decision, and rulesmd keeps GATECH behind the RADAR group.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           war_factory=True, tech_items=True, tech_hq=True,
                           enemy_cell=None)
    assert _tech_item(adapter, _army_size(adapter)) == 52
    # Both links standing, the chain is done: the rule goes quiet and the tank is
    # simply the best purchase the factory can make.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           war_factory=True, tech_items=True, tech_hq=True,
                           tech_lab=True, prism=True, enemy_cell=None)
    assert _tech_item(adapter, _army_size(adapter)) is None
    assert _first_item(adapter, building=False) == 53, _first_item(
        adapter, building=False)
    # The gates: an army of one cannot fund a 3000-credit tech tree, and neither
    # can a base that is one power plant short of running it.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS, pmap=pmap,
                           war_factory=True, tech_items=True, enemy_cell=None)
    assert int(_army_size(adapter)) < TECH_MIN_ARMY
    assert _tech_item(adapter, _army_size(adapter)) is None
    brownout = {-1: {BUILDING_SLOTS[0]}, -3: {BARRACKS_SLOT},
                -6: {BUILDING_SLOTS[0]}, -2: {BUILDING_SLOTS[2]}}
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=SPEND_SURPLUS,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=brownout,
                           war_factory=True, tech_items=True, enemy_cell=None)
    assert _standing_in_group(adapter, adapter._group_slots(-1)) < TECH_MIN_POWER
    assert _tech_item(adapter, _army_size(adapter)) is None
    # [GAAIRC] 1000 out of a 2000 bank is half the field fund.
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=1000 + TECH_RESERVE - 1,
                           extra_miners=SCALE_MIN_ARMY - N_GI, pmap=pmap,
                           war_factory=True, tech_items=True, enemy_cell=None)
    assert _tech_item(adapter, _army_size(adapter)) is None

    # The door's bar is parity now, and the 1.5x edge lives in the pocket test
    # inside `_attack_target` (round 28: r27b env3 held 25.9K credits of army
    # against 19.9K of visible mobile enemy -- 1.30x -- for 1500 decisions and
    # pressed ATTACK four times in the whole match).  Requiring 1.5x of the
    # whole battlefield *and* 1.5x at the target is a 2.25x demand the
    # out-producing Computer never grants.
    assert ATTACK_FLOOR_RATIO == 1.0
    assert _attack_allowed(ATTACK_VALUE, ATTACK_VALUE)
    assert not _attack_allowed(ATTACK_VALUE, ATTACK_VALUE + 1)
    assert not _attack_allowed(ATTACK_VALUE - 1, 0)
    assert not _attack_allowed(ATTACK_VALUE * 2, ATTACK_VALUE * 2 + 1)

    # Both sides of the gate are credits, not heads: target14 env3 ep1 sat at
    # 79 heads against ~40 (1.97 < the old 2.0) and never attacked.
    adapter, _ = build()
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    assert _force_value(adapter, _combat_slots(adapter)) == N_GI * 200

    # A raider inside the ring is a target, not a rally point.  target10 env5
    # (2026-10-22) held 25 units on the base cell under DEFEND while the
    # Computer took two refineries off the flank.  This is a defence, so the
    # raid floor does not apply: seven soldiers answer one contact 8.5 cells out.
    adapter, _ = build(enemy_cell=(8, 8), money=0)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "attack-raider", decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK)
    # The ring is 16, not 10: target13 env1 ep2 cleared one wave, read "45.3
    # cells of clear space" and sent the army out; the next wave razed the yard
    # at 550.  A contact ~15.6 cells out already has to be answered at home.
    adapter, _ = build(enemy_cell=(13, 13), money=0)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "attack-raider", decision

    # target17 env2 (2026-10-22) pressed attack-visible zero times in two
    # episodes -- 94/107 attack-raider decisions, army 5-14 cells from home.
    # The 16-cell ring is a recall only while the army cannot take the fight
    # out; 30 GIs (ATTACK_VALUE) facing the same picket has to leave.
    adapter, _ = build(gi=30, enemy_cell=(13, 13), money=0)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "attack-visible-target", decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK)
    # The push is latched: after a clash drops the ratio, the ring still does
    # not walk the army home until PUSH_HOLD_FRAMES expire.
    adapter, _ = build(gi=30, enemy_cell=(13, 13), money=0)
    assert not _army_committed(adapter)
    _start_push(adapter)
    assert _army_committed(adapter)

    # The credit gate on visible *mobile* enemies cannot see the base, and the
    # base is what killed the army.  target22 env1 (2026-10-22) is the event
    # measured: step 1000 ``army=29 atk_val=14600 def_val=8600 atk_ok=1
    # committed=1`` -> step 1200 ``army=3`` with ``enemy_bld_hp`` *rising*
    # 17650 -> 18350.  Structures answer from where they stand, so an attack is
    # only ordered against a target whose surrounding credits the army beats by
    # ATTACK_RATIO -- the actionable form of "never send everything", because
    # ATTACK addresses one whole group and cannot split the field army.
    adapter, _ = build(gi=30, enemy_buildings=5, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    contact = next(slot for slot, _c, is_building, _cost in prows
                   if not is_building)
    assert army_value == 30 * 200, army_value
    # rulesmd [TESLA] "Soviet Tesla Coil": Cost 1500, Damage 200, Range 7, and
    # the five probes stand inside one another's reach.
    assert len(prows) == 6, len(prows)
    assert pocket_min >= 5 * 1500, pocket_min
    # The old gate still waves the army out -- one picket of 200 credits -- and
    # charging the whole visible base is exactly what it was built to allow.
    assert _attack_allowed(army_value, _force_value(adapter, [contact]))
    assert not _attack_allowed(
        army_value, sum(cost for _s, _c, _b, cost in prows))
    assert army_value < ATTACK_RATIO * pockets[contact], (
        army_value, pockets[contact])
    assert _attack_target(adapter, enemies, army_value) is None
    decision = choose_teacher_action(adapter)
    assert decision.reason != "attack-visible-target", decision
    assert int(decision.action.mode) != int(CommandMode.ATTACK), decision
    # Refusing is not a push: nothing latched, so the next wave is judged fresh.
    assert not _army_committed(adapter)

    # The same army, the same five coils, one target away from the ring: the
    # isolated contact is fair game and the attack goes out.
    adapter, _ = build(gi=30, enemy_cell=(40, 40), enemy_buildings=5, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    contact = next(slot for slot, _c, is_building, _cost in prows
                   if not is_building)
    assert pockets[contact] == 200, pockets[contact]
    assert pocket_min == 200, pocket_min
    assert _attack_target(adapter, enemies, army_value) == contact
    decision = choose_teacher_action(adapter)
    assert decision.reason == "attack-visible-target", decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK)

    # Beatable is not the same as worth it.  When the base cannot be answered the
    # loop falls through to the cheapest pocket on the map, and that is a Cost=0
    # prop, so the army marches 30 cells to shoot a truck -- target23 env3/env5:
    # 77 attack presses, hp_drop 603 and 45, both bases razed at home.
    adapter, _ = build(gi=30, enemy_buildings=5, enemy_props=2, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    junk = [slot for slot, _c, _b, cost in prows if cost < ATTACK_MIN_VALUE]
    assert len(junk) == 2 and pocket_min == 0, (junk, pocket_min)
    # The junk is exactly what the pocket test alone always offers.
    assert army_value >= ATTACK_RATIO * pockets[junk[0]]
    assert _attack_target(adapter, enemies, army_value) is None
    decision = choose_teacher_action(adapter)
    assert int(decision.action.mode) != int(CommandMode.ATTACK), decision

    # The floor does not blind the army to what it can really take: same props on
    # screen, an isolated 200-credit contact, and the attack goes out.
    adapter, _ = build(gi=30, enemy_cell=(40, 40), enemy_props=2, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    junk = [slot for slot, _c, _b, cost in prows if cost < ATTACK_MIN_VALUE]
    contact = next(slot for slot, _c, is_building, _cost in prows
                   if not is_building and slot not in junk)
    assert pockets[contact] == 200 and pocket_min == 0
    assert _attack_target(adapter, enemies, army_value) == contact
    assert (choose_teacher_action(adapter).reason
            == "attack-visible-target")

    # Beatable is still not the same as worth it.  60 GIs (12000 credits) *can*
    # beat the 7700-credit pocket around the contact -- 12000 >= 1.5x7700 -- but
    # the prize is a 200-credit picket, which is the trade that cost target24
    # env2 42 of 52 units for a war_miner:1400 inside a 14200 pocket.
    adapter, _ = build(gi=60, enemy_buildings=5, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    contact = next(slot for slot, _c, is_building, _cost in prows
                   if not is_building)
    assert army_value >= ATTACK_RATIO * pockets[contact], (
        army_value, pockets[contact])
    assert 200 < ATTACK_PRIZE_RATIO * pockets[contact]
    assert _attack_target(adapter, enemies, army_value) is None
    assert (int(choose_teacher_action(adapter).action.mode)
            != int(CommandMode.ATTACK))

    # What the floor is for: an isolated harvester is 1400 of prize against its
    # own 1400-credit pocket, so the ratio is 1.0 and the army goes.
    adapter, _ = build(gi=30, enemy_cell=(40, 40), second_enemy=MINER_TYPE,
                       money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    miner = next(slot for slot, _c, _b, cost in prows if cost == 1400)
    assert pockets[miner] == 1600, pockets[miner]
    assert 1400 >= ATTACK_PRIZE_RATIO * pockets[miner]
    assert _attack_target(adapter, enemies, army_value) == miner
    assert (choose_teacher_action(adapter).reason
            == "attack-visible-target")

    # A pocket is what can shoot the attacker, not everything that shares a
    # neighbourhood.  r28a (2026-10-24) ran ~6500 decisions across three arms
    # with ``enemy_bld_hp`` monotonic (env2 3250 -> 19000) and zero structure
    # hits: every structure within STRUCTURE_CELLS was summed into every
    # neighbour's pocket, so a dense Computer base priced as one blob the army
    # never cleared 1.5x of.  Four unarmed refineries in a 2x2 block are four
    # 2000-credit prizes, not one 8000-credit defender.
    adapter, _ = build(gi=30, enemy_cell=(40, 40), soft_buildings=4, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    softs = [slot for slot, _c, building, _cost in prows if building]
    assert len(softs) == 4, len(softs)
    assert [pockets[s] for s in softs] == [2000] * 4, (
        [pockets[s] for s in softs])
    assert pocket_min == 200, pocket_min
    assert army_value >= ATTACK_RATIO * pockets[softs[0]]
    assert _attack_target(adapter, enemies, army_value) in softs
    decision = choose_teacher_action(adapter)
    assert decision.reason == "attack-visible-target", decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK)

    # The round-29 control arm must reproduce the old model exactly, or the
    # A/B compares two different things.
    import env.commander_teacher as ct
    ct.POCKET_LEGACY = True
    try:
        legacy, _legacy_min = _pocket_values(adapter, prows)
    finally:
        ct.POCKET_LEGACY = False
    assert [legacy[s] for s in softs] == [8000] * 4, (
        [legacy[s] for s in softs])

    # r29a measured the next layer: 134 attack samples spread over 34 distinct
    # targets, a median of two consecutive samples (16 decisions) on any one of
    # them, and enemy_bld_hp flat in all three arms (26250 / 25250 / 27400).
    # The army was re-tasked to the nearest new contact before it could cross
    # the 30-50 cells to a building.  The strike lock holds one target for
    # STRIKE_HOLD_FRAMES so a march can finish; a harvester that appears
    # mid-march no longer outranks the building the army is walking at.
    adapter, _miner = build(gi=30, enemy_cell=(40, 40), soft_buildings=4,
                            money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    army_value = _force_value(adapter, _combat_slots(adapter))
    soft = next(s for s in enemies
                if int(adapter._objects[s, 6]) & (1 << 9))
    soft_ptr = int(adapter._objects[soft, 0])
    assert _attack_target(adapter, enemies, army_value) == soft
    assert int(adapter._teacher_strike[1]) == soft_ptr

    # The harvester is 1400 credits at priority tier 0 and would own a fresh
    # ranking; while the lock is live it does not.
    objs = np.asarray(adapter.fs.snapshot["objects"], dtype=np.uint32)
    miner_slot = len(objs)
    row = np.zeros((1, objs.shape[1]), dtype=np.uint32)
    row[0, :7] = (0x9900, MINER_TYPE, 0x200, 25 * 256, 25 * 256, 200,
                  1 | (1 << 8))
    adapter.fs.snapshot["objects"] = np.vstack([objs, row])
    adapter.observe()
    enemies = _enemy_targets(adapter)
    assert miner_slot in enemies, enemies
    assert _attack_target(adapter, enemies, army_value) == soft
    # Released, the same state re-ranks to the harvester.
    adapter._teacher_strike = None
    assert _attack_target(adapter, enemies, army_value) == miner_slot

    # The lock lets go when its reason goes away.
    adapter._teacher_strike = (5000, soft_ptr)
    assert _attack_target(adapter, [miner_slot], army_value) == miner_slot
    adapter._teacher_strike = (5000, soft_ptr)
    assert _attack_target(adapter, [soft], 1000) is None
    adapter._teacher_strike = (4000, soft_ptr)
    adapter.snapshot["frame"] = 6000
    assert _attack_target(adapter, enemies, army_value) == miner_slot

    # A strike the group cannot close on lets go.  r30a env3 held one building
    # from dmed 55 down to 14 for 150+ decisions: the building's hp never moved
    # and the army fell 25 -> 3.  Holding is only worth it while the group is
    # closing or the target is bleeding.
    adapter, _ = build(gi=30, enemy_cell=(40, 40), soft_buildings=1, money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    army_value = _force_value(adapter, _combat_slots(adapter))
    soft = next(s for s in enemies
                if int(adapter._objects[s, 6]) & (1 << 9))
    soft_ptr = int(adapter._objects[soft, 0])
    assert _attack_target(adapter, enemies, army_value) == soft
    for _ in range(ct.UNREACHABLE_SAMPLES - 1):
        assert _attack_target(adapter, enemies, army_value) == soft
    assert _attack_target(adapter, enemies, army_value) != soft
    assert soft_ptr in adapter._teacher_unreachable
    # Blacklisted for UNREACHABLE_FRAMES, so the same state does not re-rank it.
    assert _attack_target(adapter, enemies, army_value) != soft

    # The ring does count.  The same four refineries inside five Tesla coils
    # -- rulesmd Damage 200 / Range 7 -- answer with 5 x 1500 on top of the
    # prize, and 30 GIs no longer clear the gate.  A defended refinery is a
    # fortress; only the pocket model changed, not the fight.
    adapter, _ = build(gi=30, enemy_cell=(55, 60), enemy_buildings=5,
                       soft_buildings=4, soft_cell=(59, 59), money=0)
    adapter.items[40] = replace(adapter.items[40], name="GI")
    adapter.observe()
    enemies = _enemy_targets(adapter)
    prows = _pocket_rows(adapter, enemies)
    pockets, _pocket_min = _pocket_values(adapter, prows)
    army_value = _force_value(adapter, _combat_slots(adapter))
    softs = [slot for slot, _c, building, _cost in prows if building
             and _cost == 2000]
    assert len(softs) == 4, len(softs)
    assert all(pockets[s] >= 2000 + 5 * 1500 for s in softs), pockets
    assert _attack_target(adapter, enemies, army_value) is None
    assert (int(choose_teacher_action(adapter).action.mode)
            != int(CommandMode.ATTACK))

    # Reconnaissance is one unit's job.  target11 answered SCOUT with
    # ``_pick_group`` -> ALL, so every money-poor stretch marched the entire
    # field army to the farthest passable cell (env5: 95 SCOUT presses) and left
    # the base open to raiders.  One slot, one press.
    #
    # The idle SCOUT is on a re-issue cooldown (2026-10-23): bc4 and P7 showed
    # every press was illegal under the v2 target_cell mask and the teacher
    # never emitted the NOOP the corpus needs to learn waiting.  A due frame
    # scouts one slot; a frame outside the issue window is a real wait.
    adapter, _ = build(enemy_cell=None, money=0)
    adapter.snapshot["frame"] = 0
    # The home-formation rule below also spends idle frames; the SCOUT/NOOP
    # contract is about the window, so it is measured without the formation.
    was_spread = teacher.GUARD_SPREAD
    teacher.GUARD_SPREAD = False
    try:
        decision = choose_teacher_action(adapter)
        assert decision.reason == "scout-visible-map", decision
        assert int(decision.action.mode) == int(CommandMode.SCOUT)
        assert int(decision.action.group) == int(GroupMode.SLOT)
        assert int(decision.action.unit_slot) in adapter.mobile_slots
        assert SCOUT_ISSUE_WINDOW < SCOUT_REISSUE_FRAMES
        adapter.snapshot["frame"] = SCOUT_ISSUE_WINDOW
        held = choose_teacher_action(adapter)
        assert held.reason == "hold-no-target", held
        assert int(held.action.mode) == int(CommandMode.NOOP)
    finally:
        teacher.GUARD_SPREAD = was_spread

    # The Service Depot answers the factory prerequisite group too.  When only
    # that (or another group member) stands, build-role must still want the War
    # Factory back: env1 lost the factory at ~900, the yard at ~1000, and with
    # legal=0 and no vehicle the rescue construction vehicle was unreachable.
    pmap = {-1: {BUILDING_SLOTS[0], BUILDING_SLOTS[1], BUILDING_SLOTS[2]},
            -6: {BUILDING_SLOTS[0]}, -3: {BUILDING_SLOTS[1]},
            -2: {BUILDING_SLOTS[2], 8}}
    adapter, miner = build(enemy_discovered=False, ore=True,
                           money=INVEST_RESERVE, pmap=pmap)
    assert not _war_factory_stands(adapter)
    adapter.items[47] = replace(adapter.items[47],
                                name="Allied War Factory")
    adapter.observe()
    assert int(_missing_role_item(adapter)) == 47
    # A standing War Factory, whatever else is in the group, satisfies the role.
    adapter.items[32] = replace(adapter.items[32],
                                name="Allied War Factory")
    adapter.observe()
    assert _war_factory_stands(adapter)
    assert _missing_role_item(adapter) is None

    # Two production queues, one purchase channel.  aa1 env2 (2026-10-24) pressed
    # 240 vehicles against 39 infantry over 2350 decisions -- the War Factory was
    # refilled every time it drained while the Barracks sat idle -- and the
    # standing army never passed 9 while the Computer fielded 57 -> 72 units.
    adapter, _ = build(extra_miners=MINER_CAP - 1, money=6000,
                       war_factory=True, guardian=True,
                       pending_queue=(CHEAP_TYPE,))
    assert not _queue_idle(adapter, int(QueueKind.VEHICLE))
    assert _queue_idle(adapter, int(QueueKind.INFANTRY))
    item = adapter.items[_first_item(adapter, building=False)]
    assert int(item.kind) == int(QueueKind.INFANTRY), item
    adapter, _ = build(extra_miners=MINER_CAP - 1, money=6000,
                       war_factory=True, guardian=True,
                       pending_queue=(GUARDIAN_TYPE,))
    assert _queue_idle(adapter, int(QueueKind.VEHICLE))
    item = adapter.items[_first_item(adapter, building=False)]
    assert int(item.kind) == int(QueueKind.VEHICLE), item

    # The catalog files both of these under types a ground army cannot use, and
    # r27b env5 bought two BlackHawks as "mobile AA" because nothing said so.
    some_item = next(iter(adapter.items.values()))
    air_item = replace(some_item, name="BlackHawk Transport")
    assert _is_air_item(air_item)
    naval_item = replace(some_item, name="Aegis Cruiser")
    assert _is_naval_item(naval_item)
    assert not _is_naval_item(air_item)
    tank_item = replace(some_item, name="Grizzly Battle Tank")
    assert not _is_naval_item(tank_item) and not _is_air_item(tank_item)

    # A factory target that only rises when the money cannot get through the
    # line that exists: bank >= FACTORY_BANK *and* the vehicle queue busy.
    adapter, _ = build(extra_miners=MINER_CAP - 1, money=6000,
                       war_factory=True, pending_queue=(CHEAP_TYPE,))
    assert _factory_target(adapter, 6000) == FACTORY_MAX
    assert _factory_target(adapter, 5999) == SCALE_TARGETS[-2]
    adapter, _ = build(extra_miners=MINER_CAP - 1, money=20000,
                       war_factory=True)
    assert _queue_idle(adapter, int(QueueKind.VEHICLE))
    assert _factory_target(adapter, 20000) == SCALE_TARGETS[-2]

    # An army that cannot pass ATTACK_VALUE is the only mobile defence the base
    # has, so it holds the 16-cell ring the static guns cover instead of chasing
    # a picket 26 cells out.  aa1 env2 ordered attack-field at 26 cells on
    # decision 125 -- the whole 14-unit opening army -- and fielded army=0 by
    # decision 250; it did not pass 9 for the next 1800 decisions.
    assert _local_band(False, False) < 20 <= ENGAGE_CELLS
    adapter, _ = build(gi=N_GI, enemy_cell=(20, 20), money=0)
    assert choose_teacher_action(adapter).reason != "attack-field"
    adapter, _ = build(gi=30, enemy_cell=(26, 26), money=0)
    decision = choose_teacher_action(adapter)
    assert decision.reason in ("attack-field", "attack-visible-target"), decision

    # A Patriot is dead money until an aircraft exists.  aa1 bought four by step
    # 1500 with `pocket_min` at 0 from step 500, and the army peaks fell to 18/15
    # against a control's 31.  With no air seen the ground emplacement is what
    # the rule still asks for.
    pmap_aa = {-1: {BUILDING_SLOTS[0], BUILDING_SLOTS[1], BUILDING_SLOTS[2]}}
    adapter, _ = build(money=5000, defense_item=True, pmap=pmap_aa,
                       defense_name="Allied Patriot Missile")
    choice = _defense_item(adapter)
    assert choice is None or "patriot" not in adapter.items[choice].name.lower()

    # Inbound air pins the army to the guns' own reach.  parallel1 env2 (2026-10-24)
    # stood four Patriots, fought two Kirovs with `army_near=0`, and lost 37 -> 18
    # while the Computer's air walked over the base unopposed.
    assert _local_band(True, False, air=True) == BASE_THREAT_CELLS
    assert _local_band(True, False) == ENGAGE_CELLS

    # A browned-out base is the measured endgame.  parallel1 env3 (2026-10-24)
    # stood three Power Plants (+600) against -635 of load -- 4 Patriots, the lab,
    # two Airforce HQs -- and its four Patriots never fired while 46 units went
    # to 11.  env2 at +65 shot down all three Kirovs.  So the plant is asked for
    # above the guns: a battery at negative power is furniture.
    pmap_full = {-1: {BUILDING_SLOTS[0], BARRACKS_SLOT, 6},
                 -3: {BARRACKS_SLOT}, -6: {BUILDING_SLOTS[0]},
                 -2: {BUILDING_SLOTS[2]}}
    adapter, _ = build(money=5000, war_factory=True, power_plant=True,
                       pmap=pmap_full, enemy_cell=None)
    assert _power_balance(adapter) == -25, _power_balance(adapter)
    assert _power_item(adapter) == 56, _power_item(adapter)
    decision = choose_teacher_action(adapter)
    assert decision.reason == "build-power", decision
    assert int(decision.action.item_id) == 56, decision
    assert int(decision.action.mode) == int(CommandMode.BUILD), decision
    # A base that already covers its load gets no fourth plant: the rule is a
    # floor on the balance, not a building count.
    adapter, _ = build(money=5000, power_plant=True,
                       power_plant_standing=True, pmap=pmap_full,
                       enemy_cell=None)
    assert _power_balance(adapter) == 200, _power_balance(adapter)
    assert _power_item(adapter) is None
    assert choose_teacher_action(adapter).reason != "build-power"

    # --- round 25: reach and air/ground gating come from the table ----------
    # rulesmd puts AA on the projectile, and the extractor now records it:
    # [NASAM]/[NAFLAK] resolve to [AAHeatSeeker]/[FlakProj], both AA=yes AG=no.
    table = {str(row["display_name"]): row
             for row in json.loads(
                 (AI / "env" / "tensor_rules.full.json").read_text(
                     encoding="utf-8"))}
    patriot = table["Allied Patriot Missile"]
    assert patriot["aa"] and not patriot["ag"] and patriot["range"] == 12.0
    pill = table["Allied Pill Box"]
    assert not pill["aa"] and pill["ag"] and pill["range"] == 5.5
    prism_tower = table["Allied Prism Cannon"]
    assert not prism_tower["aa"] and prism_tower["ag"]
    assert prism_tower["range"] == 8.0
    assert prism_tower["anti_armor"] == 25.0
    tesla = table["Soviet Tesla Coil"]
    assert not tesla["aa"] and tesla["ag"] and tesla["range"] == 7.0
    flak = table["Soviet Flak Cannon"]
    assert flak["aa"] and not flak["ag"] and flak["range"] == 12.0
    sentry = table["Soviet Sentry Gun"]
    assert sentry["ag"] and not sentry["aa"]

    # AA is data, not a name.  The old list knew only "patriot"; the Flak
    # Cannon is the same air-only class and used to read as a ground gun.
    adapter, _ = build(defense_item=True, defense_name="Soviet Flak Cannon",
                       money=5000)
    flak_ptr = next(item.pointer_self for item in adapter.items.values()
                    if item.name == "Soviet Flak Cannon")
    assert _is_aa_type(adapter, flak_ptr)
    adapter, _ = build(defense_item=True, money=5000)
    assert not _is_aa_type(adapter, DEFENSE_TYPE)

    # Cover is the guns' own reach, air and ground kept apart.
    adapter, _ = build(defense_item=True, defenses=1, money=5000)
    assert _cover_ring(adapter) == 5.5, _cover_ring(adapter)
    assert _cover_ring(adapter, air=True) == 0.0
    adapter, _ = build(defense_item=True, defenses=1, money=5000,
                       defense_name="Allied Patriot Missile")
    assert _cover_ring(adapter) == 0.0
    assert _cover_ring(adapter, air=True) == 12.0
    assert _local_band(False, False, cover=5.5) == 9.5
    assert _local_band(True, False, air=True, cover=12.0) == 16.0
    assert _local_band(True, False) == ENGAGE_CELLS

    # Defense selection follows the mix the Computer fields, using rulesmd's
    # own Anti*Value weights: air -> Patriot, heavy armour -> Prism Cannon.
    adapter, _ = build(money=8000, enemy_air=True, defense_item=True,
                       aa_item=True, pmap=pmap_aa)
    assert _enemy_composition(adapter)[0] == 1.0, _enemy_composition(adapter)
    choice = _defense_item(adapter)
    assert choice is not None
    assert "patriot" in adapter.items[choice].name.lower(), adapter.items[choice]
    adapter, _ = build(money=8000, heavy_enemy=True, defense_item=True,
                       prism_item=True, pmap=pmap_aa)
    assert _enemy_composition(adapter)[1] == 1.0, _enemy_composition(adapter)
    choice = _defense_item(adapter)
    assert choice is not None
    assert adapter.items[choice].name == "Allied Prism Cannon", adapter.items[choice]
    # The tower is bought off RADAR alone: no Battle Lab entry exists here.
    assert not any("lab" in item.name.lower() for item in adapter.items.values())
    # An infantry wave keeps the cheap ground gun: the Prism Cannon's 25 against
    # infantry does not pay for 3x the Pill Box.
    adapter, _ = build(money=8000, second_enemy=CIV_TYPE, defense_item=True,
                       prism_item=True, pmap=pmap_aa)
    assert _enemy_composition(adapter)[2] == 1.0, _enemy_composition(adapter)
    choice = _defense_item(adapter)
    assert choice is not None
    assert adapter.items[choice].name == "Allied Pill Box", adapter.items[choice]

    # A recon flyover is not a bomber.  [SPYP] Soviet Spy Plane crossed at
    # step ~600 in all four round25 arms and latched the AA rule: four Patriots
    # by 700-950 while the first Kirov was at 1100-3250.  Threat is the
    # projectile's damage, so 6 is below the floor and 250 is above it.
    spy = CommanderItem(90, 0x3090, 40, 41, QueueKind.AIRCRAFT, 0,
                        name="Soviet Spy Plane")
    kirov = CommanderItem(91, 0x3091, 42, 43, QueueKind.AIRCRAFT, 2000,
                          name="Kirov Airship")
    rock = CommanderItem(92, 0x3092, 44, 45, QueueKind.AIRCRAFT, 600,
                         name="Rocketeer")
    assert not _air_threat(spy), _air_threat(spy)
    assert _air_threat(kirov)
    assert _air_threat(rock)

    # The AA battery and the ground ring are separate budgets: four Patriots
    # standing must not stop the first Pill Box from being bought.
    adapter, _ = build(standing_aa=4, defense_item=True, money=5000, pmap=pmap)
    assert _defense_count(adapter) == 4, _defense_count(adapter)
    assert _ground_defense_count(adapter) == 0, _ground_defense_count(adapter)
    choice = _defense_item(adapter)
    assert choice is not None
    assert adapter.items[choice].name == "Allied Pill Box", adapter.items[choice]

    # The siege tier is its own budget: four plain Pill Boxes fill the ground
    # ring, and the next ground purchase must be the Prism (1500, RANGE 8)
    # instead of a fifth cheap Pill Box.  round25 never bought one in any arm.
    adapter, _ = build(defenses=4, defense_item=True, prism_item=True,
                       money=8000, pmap=pmap)
    assert _plain_ground_defense_count(adapter) == 4
    assert _prism_count(adapter) == 0
    choice = _defense_item(adapter)
    assert choice is not None, "plain ring full but no siege purchase"
    assert adapter.items[choice].name == "Allied Prism Cannon", adapter.items[choice]
    # ... and at PRISM_TARGET the defense rule goes quiet.
    adapter, _ = build(defenses=4, standing_prism=PRISM_TARGET,
                       defense_item=True, prism_item=True,
                       money=8000, pmap=pmap)
    assert _prism_count(adapter) == PRISM_TARGET
    assert _defense_item(adapter) is None

    # Mobile AA is picked from the table, not from a name whitelist.  Guardian, not from a name whitelist.  Guardian
    # GI's M60 cannot hit air (aa=False) but its MissileLauncher can, and the
    # Flak Track's air weapon is in the *secondary* slot too -- its name is not
    # in AA_MOBILE_NAMES, so the old picker returned None for it.
    adapter, _ = build(flak_item=True, money=5000)
    choice = _first_aa_mobile(adapter, bank=5000)
    assert choice is not None, "data-driven picker missed [HTK] secondary AA"
    assert adapter.items[choice].name == "Flak Track", adapter.items[choice]
    ggi_row = _combat_table().get("Guardian GI")
    flak_row = _combat_table().get("Flak Track")
    assert _row_hits_air(ggi_row) is True and _row_hits_air(flak_row) is True
    assert _aa_weapon_damage(ggi_row) == 40.0
    assert _aa_weapon_damage(flak_row) == 35.0
    assert _row_hits_air(_combat_table().get("Allied Pill Box")) is False

    # Damage per credit decides when both are legal: 40/400 beats 35/500.
    adapter, _ = build(guardian=True, flak_item=True, money=5000)
    choice = _first_aa_mobile(adapter, bank=5000)
    assert adapter.items[choice].name == "Guardian GI", adapter.items[choice]

    # The damage floor is a second arm: [DOG] and [ENGINEER] carry AA=yes
    # weapons that do 0 and 1 damage.  The switch is read at import, so the
    # filtered arm is checked in a fresh interpreter.
    assert AA_DAMAGE_FLOOR == 0.0
    code = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "from env.commander_teacher import AA_DAMAGE_FLOOR, _row_hits_air\n"
        "assert AA_DAMAGE_FLOOR == 10.0, AA_DAMAGE_FLOOR\n"
        "assert _row_hits_air({'aa_any': True, 'damage': 0.0}) is False\n"
        "assert _row_hits_air({'aa_any': True, 'secondary_aa': True,"
        " 'secondary_damage': 1.0}) is False\n"
        "assert _row_hits_air({'aa_any': True, 'aa': False,"
        " 'secondary_aa': True, 'secondary_damage': 40.0}) is True\n"
        "print('AA_FILTER_OK')\n" % str(AI))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True,
                          text=True, env=dict(os.environ, RA2_AA_FILTER="1"))
    assert "AA_FILTER_OK" in done.stdout, done.stderr

    # A live push is not "standing still in the open".  r59 env1 (2026-10-26)
    # had committed=1, the value gate shut, a visible enemy yard and
    # withdraw-outmatched on 131 decisions: the siege route marched 119 -> 66
    # and was then walked back to 155, twice, with the yard still at hp 1000
    # after 124 presses.  Withdraw sits below the attack rules now, so the same
    # state has to answer with the siege.
    import env.commander_teacher as teacher_mod
    adapter, _ = build(enemy_cell=(30, 30), enemy_yard=True, gi=N_GI + 20)
    _start_push(adapter)
    saved = (teacher_mod._attack_allowed, teacher_mod.SIEGE,
             teacher_mod.SIEGE_MIN_ARMY)
    teacher_mod._attack_allowed = lambda own, enemy: False
    teacher_mod.SIEGE = True
    teacher_mod.SIEGE_MIN_ARMY = 12
    try:
        decision = choose_teacher_action(adapter)
    finally:
        (teacher_mod._attack_allowed, teacher_mod.SIEGE,
         teacher_mod.SIEGE_MIN_ARMY) = saved
    assert decision.reason in ("siege-stage", "siege-yard",
                               "siege-standoff"), decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK), decision

    # r62 (2026-10-26): every siege press read `dmin=9 dmed=23..74` while the
    # yard never lost a hit point -- the head traded alone at the ring.  A
    # strung-out column gathers first (above); only a massed one names the
    # yard.
    massed, _ = build(enemy_cell=(30, 30), enemy_yard=True, gi=N_GI + 20)
    _start_push(massed)
    for index, slot in enumerate(_combat_slots(massed)):
        massed._objects[slot, 3] = 50 * 256
        massed._objects[slot, 4] = (55 + index % 6) * 256
    saved = (teacher_mod._attack_allowed, teacher_mod.SIEGE,
             teacher_mod.SIEGE_MIN_ARMY)
    teacher_mod._attack_allowed = lambda own, enemy: False
    teacher_mod.SIEGE = True
    teacher_mod.SIEGE_MIN_ARMY = 12
    try:
        decision = choose_teacher_action(massed)
    finally:
        (teacher_mod._attack_allowed, teacher_mod.SIEGE,
         teacher_mod.SIEGE_MIN_ARMY) = saved
    assert decision.reason in ("siege-yard", "siege-standoff"), decision
    assert int(decision.action.mode) == int(CommandMode.ATTACK), decision

    # ... and the recall still exists where r31a measured it: an army out with
    # no attack target the pocket test will take comes home instead of standing
    # in the open.
    adapter, _ = build(enemy_cell=(10, 10), gi=N_GI + 20)
    _start_push(adapter)
    saved = (teacher_mod._attack_allowed, teacher_mod._attack_target,
             teacher_mod.WITHDRAW_OUTMATCHED)
    teacher_mod._attack_allowed = lambda own, enemy: False
    teacher_mod._attack_target = lambda adapter_, enemies_, value: None
    teacher_mod.WITHDRAW_OUTMATCHED = True
    try:
        decision = choose_teacher_action(adapter)
    finally:
        (teacher_mod._attack_allowed, teacher_mod._attack_target,
         teacher_mod.WITHDRAW_OUTMATCHED) = saved
    assert decision.reason == "withdraw-outmatched", decision

    print("COMMANDER_TEACHER_OK")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
