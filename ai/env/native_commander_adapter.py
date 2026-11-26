"""Masks and Native command translation for the 8-head commander contract.

The policy never sees native pointers and never owns engine state.  A
``CommanderAction`` refers to snapshot slots; this adapter resolves those
slots only against the snapshot generation that produced the mask.  A caller
that observes, samples and dispatches later must pass ``generation`` to make
that requirement explicit.
"""
from __future__ import annotations

import heapq
import os
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np

from .commander_contract import (ACTION_HEADS, CommandMode, CommanderAction,
                                 GroupMode, QueueKind, masked_valid)
from .fair_observation import FairObservationView
from .faststate import (CMD_STATE_ERROR, CMD_STATE_OK, passable_mask)


# ra2yrproto.ra2yr.UnitAction values used by the shared-memory command ring.
NATIVE_DEPLOY = 1
NATIVE_MOVE = 6
NATIVE_ATTACK = 8
NATIVE_REPAIR = 9
NATIVE_STOP = 10
NATIVE_ATTACK_MOVE = 12
NATIVE_MISSION_HARVEST = 10
NATIVE_MISSION_RETURN = 12
# A depot order is Mission::Repair(20) on the unit, with the Service Depot as
# target.  Measured 2026-10-25 (r43, engine-side mission probe): Mission::Enter
# never survives the click path -- the unit ends up on Mission::Move(2) and then
# Guard(5) at 1.0-1.4 cells from the depot with flat HP, so Enter and Move are
# indistinguishable and neither docks.  Repair is the mission whose engine
# handler drives a vehicle onto a UnitRepair building's pad and pays per step.
NATIVE_MISSION_REPAIR = 20

# Frames a deploy press needs before it is safe to press the same squad again.
# Measured 2026-10-21: a GI's bit lands about twelve frames after the opcode,
# while a decision interval is ten, so a rule that re-reads "not deployed yet"
# and presses again cancels the order it just sent.
DEPLOY_SETTLE_FRAMES = 40

# A vehicle sent to the Service Depot is taken out of every order pool until it
# is repaired.  Measured 2026-10-24 (r37): 15 accepted Mission::Repair orders
# carried 0 of them onto the pad -- the vehicles sat 10-38 cells out with flat
# HP while each later decision's group order re-targeted them -- so the mission
# is not a commitment by itself.  The lock is the commitment: while it holds,
# ``_mobile_slots`` (and therefore every group selector, the mask, and the
# teacher's army count) does not contain the vehicle.
# Frames are the snapshot's logic frame; a decision is ~10 frames at
# GameSpeed=1, so 1500 frames is ~150 decisions of driving time.  A vehicle
# that reaches the pad gets the longer window because the repair itself is
# what pays for the trip.
DOCK_LOCK_FRAMES = 1500
DOCK_HOLD_FRAMES = 3000
DOCK_NEAR_CELLS = 3.0

# A building's object row holds the north-west corner of its foundation
# (BuildingClass::GetPlacementRect: X = location.X, width = foundation*256), so
# ``_object_cell`` is that corner, not the pad.  rulesmd's [GADEPT]
# ``NumberImpassableRows=1 ; ... It counts from game west`` blocks the west
# column, so a dock order aimed at the anchor cell parks the vehicle beside the
# pad with its HP flat (r41/r42/r43b).  r44 aimed at every footprint cell in
# turn and HP only climbed on ``anchor + (1, 1)``, the foundation centre: env7
# 200->232->392->600 and env5 237->300, cash falling in both.  A destroyed
# depot is rebuilt on a new anchor, so the cell is recomputed from the live
# object row at press time.
DOCK_CELL_OFFSET = (1, 1)

# The sidebar wrench is a mode, not a click: the engine repairs a structure and
# charges per step until it is whole.  r47 released the press after 600 frames
# without a fresh HP point and lost the repairs that were working (P4 fell from
# 86% to 20%): incoming fire cancels the gain long before the mode stops paying,
# and a structure under fire is exactly when the wrench is worth having.  The
# only stop condition is the bank.  r46b left a press running with 741 credits
# and came back to 1 -- nothing could be repaired or built afterwards -- so the
# wrench is released, and refused, once cash falls below this floor.  The round
# scripts already set the floor (RA2_REPAIR_MIN_MONEY); it used to be inert.
REPAIR_CASH_FLOOR = int(os.environ.get("RA2_REPAIR_MIN_MONEY", "500"))

# How far one attack-move order may name a destination from the army.  A whole
# episode of the 6000-decision siege batch (env1, 2026-10-23) spent a 55-unit
# press on a free ring cell 69 cells away and every unit stood in Guard for the
# next 275 decisions; the same teacher's recall orders, always to a cell a few
# cells off, moved up to 40 units at once.  One order now advances the army by
# at most this many cells, and the cell is chosen by BFS over passable,
# unoccupied terrain rather than by distance alone.
MARCH_CELLS = 24.0

# Cells one press advances along the *ground route* to the target.  The BFS
# horizon above is a reachability probe, not a route: on arctic_circle the two
# bases sit on opposite shores of the central lake, so a 24-step search from
# our shore can only name a cell on our shore.  r53 pressed the enemy yard 17
# times with `c44,178` -- 19 cells short of it -- the yard HP never moved off
# 1000, and the army median distance to the yard stayed 26-36 for 1500
# decisions while the units sat at home.  Each press now walks MARCH_STEP cells
# down a full-map distance field, so a long lake detour is still followed.
MARCH_STEP = 18

# Extra route cost for a cell inside a structure's footprint (see _path_field).
# A hard wall of occupied cells sealed the enemy yard inside its own base --
# r57 env1 printed r30, thirty reachable cells, and fell back to the straight
# line.  A penalty keeps every cell reachable while still preferring a detour.
BLOCK_COST = 6

# Once the leading unit is this close to a structure, name the structure itself
# instead of a march waypoint.  ``_march_cell`` starts from the army's *median*
# cell, so a column strung out along a road gets a waypoint a full MARCH_STEP
# ahead of the median even when the head is already at the wall: r60 env1
# (2026-10-26) pressed ``dmin=9 dmed=26 c40,167 p71`` with 18 units -- the
# waypoint sat 9 cells from the enemy yard, outside Grizzly range (5) and
# inside the base's defences, and the ground route went 71 -> 88 while the
# army fell 18 -> 12.  A Grizzly's range is 5 cells, and the base ring's guns
# cover roughly 6, so 12 cells is "in contact": close enough that the engine's
# own attack-move onto the building will engage, far enough that a straggler
# column does not get walked past a fight it should take.
CONTACT_CELLS = 12.0

# Decisions an accepted production order gets to show an effect in before the
# probe window is called a failure.  One build starts well inside this window;
# ten seconds of no money movement and no limbo object is the engine saying no.
PRODUCE_PROBE_DECISIONS = 20

# Consecutive failed windows before an item is called unbuildable.  target12
# (2026-10-22) lost GI / Grizzly / IFV / Chrono Miner this way after a *single*
# quiet window -- every one of them had been produced earlier in the same match.
# A refused press while the factory is busy, or a delivery masked by harvesting,
# is not a dead button, so one window must never be enough.
PRODUCE_PROBE_FAILS = 3

# How many decisions a produce press may stay unsettled before its ring slot is
# given up on.  The game thread drains the ring on its own tick and decisions
# are ticks apart, so an entry still EMPTY after this many reads means the ring
# stalled, not that the engine is slow.
SETTLE_MAX_AGE = 8

# The ring code of a permanently unbuildable item: the DLL answers PRODUCE with
# ``30 + CanBuildResult`` and CanBuildResult::Unbuildable is 0.  -1
# (TemporarilyUnbuildable, code 29) is money/power/prerequisite, which can
# change within the episode and must not ban anything.
PRODUCE_UNBUILDABLE_CODE = 30

# Two dogs, early, picket only.  The press is capped as well as the live count:
# target9 (2026-10-22) pressed one dog 181-247 times per episode because the
# engine refused every order (queue columns stayed zero, own limbo stayed zero)
# and _resolve_produce_probe read the concurrent ~40-credit-per-decision spend
# as delivery, so the dead button was never blacklisted and _dog_count never
# reached the cap.  The cap has to be on *presses* rather than on the fielded
# count alone because an ordered dog is invisible to _already_producing until
# it is delivered: the probe clears as soon as money drops, and the barracks
# queue column only shows the type at delivery.  target20 (2 arms x 600) proved
# both halves of that -- with the house filter in place no press hit the
# forbidden [DOG] section any more (zero item=Attack Dog, zero ADAPTER_ABI_BAN),
# yet a press cap of 4 still spent four presses and 800 credits to field two
# dogs.
DOG_PRESS_CAP = 2

OBJECT_ON_MAP = 1
OBJECT_DEPLOYED = 2
OBJECT_IN_LIMBO = 4
OBJECT_DISCOVERED = 1 << 8
OBJECT_IS_BUILDING = 1 << 9
HOUSE_CURRENT_PLAYER = 2


@dataclass(frozen=True)
class CommanderItem:
    """One item the commander may produce or build.

    ``pointer_self``, ``array_index`` and ``rtti`` are the native
    ``enqueue_produce`` tuple.  They remain internal to the adapter and are
    never part of the policy observation.
    """

    item_id: int
    pointer_self: int
    array_index: int
    rtti: int
    kind: int = int(QueueKind.ANY)
    cost: int = 0
    name: str = ""
    is_refinery: bool = False
    is_base: bool = False
    prerequisites: tuple = ()
    # ``ForbiddenHouses`` of rulesmd resolved against our own house type: the
    # engine's CanBuild refuses these outright.  Two sections can share a
    # display name and differ here -- [DOG] "Attack Dog" is forbidden to every
    # Allied house while [ADOG] "Allied Attack Dog" is the buildable one -- so
    # a name match alone presses a button the engine will never fire.
    forbidden_here: bool = False
    # rulesmd ``Strength``; the snapshot carries current health only, so the
    # repair rules need the maximum from the catalog.  Kept last because older
    # call sites pass `name` positionally.
    strength: int = 0

    def command(self) -> tuple[int, int, int]:
        return (int(self.pointer_self), int(self.array_index), int(self.rtti))


def _empty_mask() -> dict[str, np.ndarray]:
    return {
        name: np.zeros(int(size), dtype=np.int8)
        for name, size in ACTION_HEADS.items()
    }


def v2_cell_valid(passable: Optional[np.ndarray],
                  known: Optional[np.ndarray],
                  height: int, width: int) -> np.ndarray:
    """Clickable map cells for the v2 ``target_cell`` head.

    A cell the player already knows is clickable only when it is passable.  A
    cell under the shroud is clickable whatever the terrain beneath it: the
    player can order a move into the fog and the engine resolves the path.
    Masking unknown cells by ``passable`` made every SCOUT illegal (bc4:
    316/316 presses, P7 teacher: 631/631) because the rule teacher deliberately
    picks the farthest cell, which is usually unexplored; it also leaked the
    hidden terrain through which cells stayed legal.  When no passability grid
    exists nothing is known to be blocked, so every cell is clickable.
    """
    valid = np.ones((height, width), dtype=bool)
    if passable is not None:
        valid &= np.asarray(passable)[:height, :width].astype(bool)
    if known is not None:
        valid |= ~np.asarray(known)[:height, :width].astype(bool)
    return valid


def _match_name(name: str) -> str:
    """Fold a type name for rulesmd lookups: ``G.I.`` == ``GI``."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


@lru_cache(maxsize=1)
def _default_deploy_names() -> frozenset[str]:
    """Types opcode 1 can deploy: every rulesmd deployer.

    Measured 2026-10-21: opcode 1 is the Ctrl+D hotkey, and a GI's
    ``SequenceAnim`` goes 0 -> 28 (``Sequence::Deployed``) right after it, so
    foot ``Deployer=yes`` soldiers belong in the mask.  Earlier versions
    restricted it to ``DeploysInto`` transformers on the belief that infantry
    could not deploy; that belief came from a ``deployed`` bit the parser never
    filled in.  Fail closed if the rulesmd table is missing.
    """
    try:
        from .ra2_rules import Capabilities
        return frozenset(_match_name(name)
                         for name in Capabilities.load().deploy_names())
    except Exception as exc:                       # noqa: BLE001
        print("ADAPTER_DEPLOY_TABLE_UNAVAILABLE %s" % exc, flush=True)
        return frozenset()


class NativeCommanderAdapter:
    """Translate ``CommanderAction`` values into the Native command ring.

    Parameters
    ----------
    faststate:
        A ``FastState``-compatible object exposing ``read()``,
        ``read_map_grid()``, ``enqueue_unit_order()``,
        ``enqueue_unit_mission()`` and ``enqueue_produce()``.
    items:
        The production catalog.  Unknown item ids are always masked.
    type_kinds:
        Optional native TechnoType pointer -> ``QueueKind`` mapping.  It is
        used by ``INFANTRY``/``VEHICLES`` groups and to avoid selecting
        buildings as mobile units.
    base_cell:
        Optional fallback ``(x, y)`` for DEFEND/RETREAT when the action does
        not carry a target cell.
    deployable_names:
        Type names that may deploy, matched against the runtime catalog names
        to gate the DEPLOY head, so a tank can never be ordered to deploy.
        ``None`` loads the ``DeploysInto`` set from
        ``ai/data/capabilities.json`` -- the only deploy opcode 1 performs.
        An explicit list re-gates the head, which is how the offline tests
        stand in a deployable type.
    """

    def __init__(self, faststate, items: Iterable[CommanderItem] = (),
                 type_kinds: Optional[dict[int, int]] = None,
                 base_cell: Optional[tuple[int, int]] = None,
                 require_discovered: bool = True,
                 fair_view: bool = False,
                 require_known_cells: bool = False,
                 deployable_names: Optional[Iterable[str]] = None,
                 prerequisite_map: Optional[dict[int, set[int]]] = None) -> None:
        self.fs = faststate
        self.items = {int(item.item_id): item for item in items}
        self.prerequisite_map = prerequisite_map
        # ``[BuildingTypes]`` slot of every building type in the catalog, keyed by
        # its type pointer.  Prerequisites live in this space, see
        # _owned_building_slots.
        self._building_slot = {
            int(item.pointer_self): int(item.array_index)
            for item in self.items.values()
            if int(item.kind) == int(QueueKind.BUILDING)}
        self._building_name = {
            int(item.array_index): str(item.name)
            for item in self.items.values()
            if int(item.kind) == int(QueueKind.BUILDING)}
        # Queue entries are carried as type pointers (``factory_queue``), so the
        # money they will take at delivery has to be looked up in that space.
        self._cost_by_type = {int(item.pointer_self): int(item.cost)
                              for item in self.items.values()}
        # rulesmd ``Strength`` per type, for the damage ratio the repair rules
        # read.  The snapshot carries current health only.
        self._strength_by_type = {
            int(item.pointer_self): int(getattr(item, "strength", 0) or 0)
            for item in self.items.values()}
        # Items the engine refused, learned from its own reaction rather than
        # from modelled rules: see _arm_produce_probe.
        self.illegal_items: set[int] = set()
        # Items already proven producible in this episode.  A button that has
        # delivered once is not dead, whatever a later quiet window looks like.
        self._produced_items: set[int] = set()
        # Consecutive failed probe windows per item, cleared by any evidence.
        self._probe_fails: dict[int, int] = {}
        # Dog orders that actually reached the ring.  Kept apart from the live
        # count because a refused press leaves no dog behind to count.
        self.dog_presses = 0
        # Every accepted produce press bumps this.  A pending probe records the
        # sequence it was armed at, so a credit drop caused by some *other*
        # purchase cannot be read as proof that its own order landed.
        self._press_seq = 0
        self._pending_press: Optional[tuple[int, int, int, int]] = None
        # Produce presses whose ring slot has not settled yet.  The game thread
        # drains the ring on its own tick, so the state read at press time races
        # it; the settled code is the engine's verdict on the order itself.
        # [dog] (2026-10-22) pressed [DOG] twice per episode for months with
        # ``ok=True``: CanBuild refuses that section for an Allied house, and
        # the refusal was never read back, so the dead button stayed in the
        # mask and every "dog" counter stayed at zero.
        self._unsettled: list[list[int]] = []
        # (vehicle pointer, {cell: presses}) for the deploy that is supposed to
        # turn a construction vehicle into a yard -- owned by the teacher's
        # rescue rule, which needs to know when a cell's button has stopped
        # working.  Per cell because the yard's 3x3 footprint makes the terrain
        # under the vehicle part of the order.
        self._rescue_deploy: Optional[tuple[int, dict]] = None
        # (vehicle pointer, target cell, frame issued) while the rescue walks
        # the vehicle to a footprint that is clear.
        self._rescue_move: Optional[tuple[int, tuple[int, int], int]] = None
        self.type_kinds = {int(k): int(v)
                           for k, v in (type_kinds or {}).items()}
        names = (_default_deploy_names() if deployable_names is None
                 else deployable_names)
        self.deployable_names = {_match_name(name) for name in names}
        self._deploy_types = {
            int(item.pointer_self) for item in self.items.values()
            if _match_name(item.name) in self.deployable_names}
        self.base_cell = base_cell
        self.require_discovered = bool(require_discovered)
        self.fair_view = bool(fair_view)
        self.require_known_cells = bool(require_known_cells)
        self.snapshot = None
        self.map_grid = None
        self.generation = 0
        self.map_seq = -1
        self.mask = _empty_mask()
        self._own_house = 0
        self._money = 0
        self._objects = np.zeros((0, 16), dtype=np.uint32)
        self._own_slots: list[int] = []
        self._mobile_slots: list[int] = []
        self._deploy_slots: list[int] = []
        self._target_slots: list[int] = []
        self._refinery_slots: list[int] = []
        self._repair_slots: list[int] = []
        self._damaged_vehicle_slots: list[int] = []
        # Vehicle pointer -> frame the depot order was issued.  Only one
        # vehicle docks at a time; see DOCK_LOCK_FRAMES.
        self._dock_until: dict[int, int] = {}
        # Structure pointer -> (frame of last HP gain, HP then).  The bridge
        # sends an explicit on/off state, so this only prevents redundant
        # represses and drives the off press in _prune_wrench; see
        # WRENCH_FLAT_FRAMES.
        self._wrench_on: dict[int, tuple[int, int]] = {}
        self._wrench_off_n = 0
        self._base_cell: Optional[tuple[int, int]] = base_cell
        self._map_width = 0
        self._map_height = 0
        self._passable: Optional[np.ndarray] = None
        self._known_cells: Optional[np.ndarray] = None
        self._ore_cells: Optional[np.ndarray] = None
        self._deploy_frame: Optional[int] = None
        self._blocked_cells: set[tuple[int, int]] = set()
        self._blocked_gen = -1

    # ---------------------------------------------------------------- state
    @property
    def own_house(self) -> int:
        return self._own_house

    @property
    def mobile_slots(self) -> list[int]:
        return list(self._mobile_slots)

    @property
    def deploy_slots(self) -> list[int]:
        return list(self._deploy_slots)

    @property
    def deploy_ready_slots(self) -> list[int]:
        """Deployable slots still standing -- the ones DEPLOY would put down."""
        return [slot for slot in self._deploy_slots
                if not int(self._objects[slot, 6]) & OBJECT_DEPLOYED]

    @property
    def deployed_slots(self) -> list[int]:
        """Own orderable slots already in the deploy pose.

        ``deploy_slots`` is the toggle pool and mixes both directions, so a
        teacher that presses DEPLOY needs this one to stop pressing once the
        squad is down.
        """
        return [slot for slot in self._own_slots
                if int(self._objects[slot, 6]) & OBJECT_DEPLOYED
                and not self._is_building(self._objects[slot])]

    @property
    def deploy_settled(self) -> bool:
        """False while the last DEPLOY press is still inside its animation.

        The opcode is a toggle and the ``deployed`` bit only appears when the
        sequence lands, so between the press and the bit every observer sees a
        squad that is still standing.  A rule that presses again in that window
        undoes its own order -- measured 2026-10-21, 200 presses in a row left
        ``down`` at zero for the whole match.
        """
        if self._deploy_frame is None:
            return True
        frame = int((self.snapshot or {}).get("frame", 0) or 0)
        return frame - self._deploy_frame >= DEPLOY_SETTLE_FRAMES

    @property
    def own_slots(self) -> list[int]:
        return list(self._own_slots)

    @property
    def own_building_slots(self) -> list[int]:
        return [slot for slot in self._own_slots
                if self._kind_for_type(int(self._objects[slot, 1]))
                == int(QueueKind.BUILDING)]

    @property
    def repair_slots(self) -> list[int]:
        """Own structures below 90% health: what the wrench can act on."""
        return list(self._repair_slots)

    @property
    def damaged_vehicle_slots(self) -> list[int]:
        """Own vehicles below 90% health that the Service Depot can take."""
        return list(self._damaged_vehicle_slots)

    @property
    def docked_vehicle_slots(self) -> list[int]:
        """Vehicles currently held out of the pools by a depot order."""
        if not self._dock_until:
            return []
        return [slot for slot in self._own_slots
                if int(self._objects[slot, 0]) in self._dock_until]

    @property
    def target_slots(self) -> list[int]:
        return list(self._target_slots)

    @property
    def refinery_slots(self) -> list[int]:
        return list(self._refinery_slots)

    def observe(self, known_cells: Optional[np.ndarray] = None
                ) -> Optional[dict[str, np.ndarray]]:
        """Read one stable snapshot and rebuild the per-head masks.

        ``None`` means the bridge has no stable snapshot.  In that case all
        non-NOOP heads are left masked, rather than guessing stale state.
        """
        snap = self.fs.read()
        if snap is None:
            self.snapshot = None
            self.generation = 0
            self._blocked_gen = -1
            self.mask = _empty_mask()
            self.mask["mode"][int(CommandMode.NOOP)] = 1
            return None

        self.generation = int(snap.get("seq", 0))
        self._refresh_map(snap)
        self._known_cells = None
        if self.fair_view:
            fair = FairObservationView().filter(
                snap, self.map_grid, known_cells=known_cells)
            snap = fair.snapshot
            if fair.map_grid is not None:
                self._known_cells = fair.map_grid["known"]
        self.snapshot = snap
        self._ingest_snapshot(snap)
        self._build_mask()
        return self.mask

    def build_v2_mask(self) -> dict[str, np.ndarray]:
        """Build the v2 mask from the current v1 snapshot."""
        from .commander_contract_v2 import ACTION_HEADS_V2, MAP_CELLS
        mask = {
            name: np.zeros(size, dtype=np.int8)
            for name, size in ACTION_HEADS_V2.items()
        }
        for name in ("mode", "group", "unit_slot", "target_slot",
                     "item_id", "queue"):
            mask[name] = np.asarray(self.mask[name], dtype=np.int8).copy()
        mask["repeat"][:] = 1
        h = min(int(self._map_height), 512)
        w = min(int(self._map_width), 512)
        if h <= 0 or w <= 0:
            return mask
        valid = v2_cell_valid(self._passable, self._known_cells, h, w)
        cells = np.zeros((512, 512), dtype=np.int8)
        cells[:h, :w] = valid.astype(np.int8)
        mask["target_cell"] = cells.reshape(MAP_CELLS)
        return mask

    def observe_v2(self, known_cells: Optional[np.ndarray] = None):
        mask = self.observe(known_cells=known_cells)
        if mask is None:
            return None
        return self.build_v2_mask()

    def _ingest_snapshot(self, snap: dict) -> None:
        houses = np.asarray(snap.get("houses", np.zeros((0, 16),
                                                        dtype=np.uint32)),
                            dtype=np.uint32)
        objects = np.asarray(snap.get("objects", np.zeros((0, 16),
                                                          dtype=np.uint32)),
                             dtype=np.uint32)
        self._objects = objects
        current = np.nonzero(houses[:, 4] & HOUSE_CURRENT_PLAYER)[0]
        if current.size:
            row = int(current[0])
            self._own_house = int(houses[row, 0])
            self._money = int(houses[row, 1])
        else:
            self._own_house = 0
            self._money = 0

        self._own_slots = []
        self._mobile_slots = []
        self._deploy_slots = []
        self._target_slots = []
        self._refinery_slots = []
        # Own objects the engine can repair: damaged structures (sidebar
        # wrench) and damaged vehicles (Service Depot dock).  The teacher needs
        # both lists; the mask only needs to know they are non-empty.
        self._repair_slots = []
        self._damaged_vehicle_slots = []
        if objects.size == 0:
            self._dock_until = {}
            self._wrench_on = {}
            return
        for slot, row in enumerate(objects):
            pointer = int(row[0])
            if pointer == 0:
                continue
            flags = int(row[6])
            if not (flags & OBJECT_ON_MAP):
                continue
            if flags & OBJECT_IN_LIMBO:
                # A limbo object is not on the field.  commands_game.cpp's
                # perform() looks each address up with !in_limbo() and throws
                # when it is missing, which aborts the rest of a multi-object
                # order; execute_fast_command catches it as code 90, so the
                # ring reports ERROR while every later object silently gets
                # nothing.  _result used to read only the sequence number, so
                # the whole group was recorded as ok=True.  Keep limbo objects
                # out of the order pools and out of the counts.
                continue
            house = int(row[2])
            if house == self._own_house:
                self._own_slots.append(slot)
                deployed = bool(flags & OBJECT_DEPLOYED)
                if not self._is_building(row):
                    # Measured 2026-10-21 (env4, match #5): a deployed foot
                    # soldier refuses MOVE -- its mission never leaves Guard and
                    # its destination is not rewritten -- while the deploy
                    # command it came from stands it back up.  So deployed
                    # objects wait here, and the way to move one again is
                    # DEPLOY, not MOVE.
                    if not deployed:
                        self._mobile_slots.append(slot)
                    if int(row[1]) in self._deploy_types:
                        self._deploy_slots.append(slot)
                if self._is_refinery_type(int(row[1])):
                    self._refinery_slots.append(slot)
                strength = self._strength_by_type.get(int(row[1]), 0)
                if strength > 0 and int(row[5]) * 10 < strength * 9:
                    if self._is_building(row):
                        # The wrench charges per step and outruns the bank
                        # when the structure is under fire, so a thin bank
                        # makes it unavailable rather than a dead button.
                        if int(self._money) >= REPAIR_CASH_FLOOR:
                            self._repair_slots.append(slot)
                    elif not deployed and \
                            self._kind_for_type(int(row[1])) == \
                            int(QueueKind.VEHICLE) and \
                            int(row[1]) not in self._deploy_types and \
                            not self._is_miner_type(int(row[1])):
                        # Only a vehicle docks on a UnitRepair building, and a
                        # harvester is never ordered anywhere: its ore cycle is
                        # the engine's and any order freezes the economy.  An
                        # MCV is excluded too -- its repair is to deploy.
                        self._damaged_vehicle_slots.append(slot)
            else:
                if not self.require_discovered or \
                        (flags & OBJECT_DISCOVERED):
                    self._target_slots.append(slot)

        if self._base_cell is None:
            # Prefer an explicitly marked base building, then any own
            # building, then the first own object.
            base_slot = None
            for slot in self._own_slots:
                type_ptr = int(objects[slot, 1])
                if self._is_base_type(type_ptr):
                    base_slot = slot
                    break
            if base_slot is None:
                for slot in self._own_slots:
                    if self._is_building(objects[slot]):
                        base_slot = slot
                        break
            if base_slot is None and self._own_slots:
                base_slot = self._own_slots[0]
            if base_slot is not None:
                self._base_cell = self._object_cell(base_slot)

        self._prune_docks(int(snap.get("frame", 0) or 0))
        self._prune_wrench()
        if self._dock_until:
            self._mobile_slots = [
                s for s in self._mobile_slots
                if int(objects[s, 0]) not in self._dock_until]

    @property
    def wrench_on(self) -> frozenset[int]:
        """Structures whose wrench press is believed to still be running."""
        return frozenset(self._wrench_on)

    def _wrench_off(self, ptr: int) -> None:
        """Switch a running repair off (state 0, not a toggle)."""
        self._wrench_off_n += 1
        self.fs.enqueue_unit_order(
            NATIVE_REPAIR, (), has_coordinates=False,
            target_object=int(ptr), wrench_off=True)

    def _prune_wrench(self) -> None:
        """Forget wrenches the engine has ended; release the rest when broke.

        The mode stops on its own at full health, so a whole structure needs
        no off order.  Everything else stays on -- r47 proved that a flat-HP
        timeout cuts working repairs, because incoming fire cancels the gain
        long before the wrench stops paying.  Cash is the stop condition: once
        the bank is under the floor, production gets the credits instead.
        """
        if not self._wrench_on:
            return
        rows = {int(self._objects[s, 0]): s for s in self._own_slots}
        broke = int(self._money) < REPAIR_CASH_FLOOR
        keep: dict[int, tuple[int, int]] = {}
        for ptr, (start, hp) in self._wrench_on.items():
            slot = rows.get(ptr)
            if slot is None:
                continue                     # destroyed: nothing left to pay
            strength = self._strength_by_type.get(int(self._objects[slot, 1]), 0)
            if strength > 0 and int(self._objects[slot, 5]) >= strength:
                continue                     # whole: the engine stopped itself
            if broke:
                self._wrench_off(ptr)
                continue
            keep[ptr] = (start, hp)
        self._wrench_on = keep

    def _depot_cell(self) -> Optional[tuple[int, int]]:
        slot = self._depot_slot()
        return None if slot is None else self._object_cell(slot)

    def _distance_to(self, slot: int,
                     cell: tuple[int, int]) -> float:
        dx = float(int(self._objects[slot, 3])) / 256.0 - float(cell[0])
        dy = float(int(self._objects[slot, 4])) / 256.0 - float(cell[1])
        return (dx * dx + dy * dy) ** 0.5

    def _prune_docks(self, frame: int) -> None:
        """Drop a dock order once it is done, impossible, or expired.

        A vehicle leaves the lock when it is fully repaired (the pad's job is
        done), when its pointer is gone (destroyed), when the depot is gone (the
        mission can never land), or when the window closes.  The window is
        longer for a vehicle already next to the pad: the drive is what the
        short window pays for, the dock is what the long one does.
        """
        if not self._dock_until:
            return
        rows = {int(self._objects[s, 0]): s for s in self._own_slots}
        pad = self._depot_cell()
        live: dict[int, int] = {}
        for ptr, start in self._dock_until.items():
            slot = rows.get(ptr)
            if slot is None or pad is None:
                continue
            strength = self._strength_by_type.get(
                int(self._objects[slot, 1]), 0)
            if strength <= 0 or int(self._objects[slot, 5]) >= strength:
                continue
            window = (DOCK_HOLD_FRAMES
                      if self._distance_to(slot, pad) <= DOCK_NEAR_CELLS
                      else DOCK_LOCK_FRAMES)
            if frame - start < window:
                live[ptr] = start
        self._dock_until = live

    def _kind_for_type(self, type_ptr: int) -> int:
        if type_ptr in self.type_kinds:
            return int(self.type_kinds[type_ptr])
        # A production catalog also maps a native type pointer to a queue.
        for item in self.items.values():
            if int(item.pointer_self) == int(type_ptr):
                return int(item.kind)
        return int(QueueKind.ANY)

    def _is_building(self, row: np.ndarray) -> bool:
        """Structures only.  ``Deployed`` is a deploy pose, which a foot
        soldier has as well, so the engine's type bit is the building test;
        the catalog kind keeps this correct for DLLs without that bit."""
        return bool(int(row[6]) & OBJECT_IS_BUILDING) or \
            self._kind_for_type(int(row[1])) == int(QueueKind.BUILDING)

    def _object_cell(self, slot: int) -> tuple[int, int]:
        """Convert FastState's lepton coordinates to a map cell."""
        return (int(self._objects[slot, 3]) // 256,
                int(self._objects[slot, 4]) // 256)

    def _is_refinery_type(self, type_ptr: int) -> bool:
        return any(int(item.pointer_self) == int(type_ptr)
                   and bool(item.is_refinery)
                   for item in self.items.values())

    def _is_base_type(self, type_ptr: int) -> bool:
        return any(int(item.pointer_self) == int(type_ptr)
                   and bool(item.is_base)
                   for item in self.items.values())

    def _refresh_map(self, snap: dict) -> None:
        map_seq = int(snap.get("map_seq", 0))
        grid = None
        if map_seq != self.map_seq:
            reader = getattr(self.fs, "read_map_grid", None)
            if reader is not None:
                grid = reader()
            if grid is not None:
                self.map_seq = int(grid.get("map_seq", map_seq))
                self.map_grid = grid
        if self.map_grid is not None:
            self._map_width = int(self.map_grid["width"])
            self._map_height = int(self.map_grid["height"])
            self._passable = passable_mask(self.map_grid)
            tiberium = self.map_grid.get("tiberium_value")
            self._ore_cells = (np.argwhere(np.asarray(tiberium) > 0)
                               if tiberium is not None else None)
        else:
            self._map_width = int(snap.get("map_width", 0) or 0)
            self._map_height = int(snap.get("map_height", 0) or 0)
            self._passable = None
            self._ore_cells = None

    # ---------------------------------------------------------------- mask
    def _build_mask(self) -> None:
        mask = _empty_mask()
        mask["mode"][int(CommandMode.NOOP)] = 1
        mask["queue"][int(QueueKind.ANY)] = 1

        for slot in self._mobile_slots:
            if 0 <= slot < len(mask["unit_slot"]):
                mask["unit_slot"][slot] = 1
        # A deployed soldier is not mobile but is still orderable: the deploy
        # command toggles it.  ``unit_slot`` cannot express per-mode legality,
        # so a MOVE onto these slots stays selectable and translate() rejects
        # it -- a counted rejection beats an order the engine ignores.
        for slot in self._deploy_slots:
            if 0 <= slot < len(mask["unit_slot"]):
                mask["unit_slot"][slot] = 1
        for slot in self._target_slots:
            if 0 <= slot < len(mask["target_slot"]):
                mask["target_slot"][slot] = 1
        # RETURN targets own refineries; ATTACK targets other houses.  Both
        # share the target_slot head and are distinguished by mode.
        for slot in self._refinery_slots:
            if 0 <= slot < len(mask["target_slot"]):
                mask["target_slot"][slot] = 1

        if self._mobile_slots:
            for mode in (CommandMode.MOVE, CommandMode.DEFEND,
                         CommandMode.SCOUT, CommandMode.RETREAT):
                mask["mode"][int(mode)] = 1
            mask["group"][int(GroupMode.SLOT)] = 1
        # The group heads name units the commander can still order, not only
        # units that can walk.  A deployed soldier ignores every move route
        # (measured 2026-10-21, match #8) but DEPLOY toggles it, so deriving
        # these from mobile_slots alone left no legal action at all once a
        # whole infantry group had deployed -- an army frozen in the sandbag
        # pose for the rest of the match.
        orderable = list(self._mobile_slots) + [
            slot for slot in self._deploy_slots
            if slot not in self._mobile_slots]
        for group, kind in ((GroupMode.INFANTRY, QueueKind.INFANTRY),
                           (GroupMode.VEHICLES, QueueKind.VEHICLE)):
            if any(self._kind_for_type(int(self._objects[s, 1])) == int(kind)
                   for s in orderable):
                mask["group"][int(group)] = 1
        # ALL is also the harmless group value for production/build actions
        # when the base currently owns no mobile unit.
        mask["group"][int(GroupMode.ALL)] = 1
        if self._target_slots:
            mask["mode"][int(CommandMode.ATTACK)] = 1
        if self._deploy_slots:
            mask["mode"][int(CommandMode.DEPLOY)] = 1
        if self._refinery_slots and self._mobile_slots:
            mask["mode"][int(CommandMode.RETURN)] = 1
        if self._ore_cells is not None and len(self._ore_cells) and \
                self._mobile_slots:
            mask["mode"][int(CommandMode.HARVEST)] = 1

        # Two different mechanics under one mode: the sidebar wrench on a
        # damaged structure, and a damaged vehicle's dock at the Service
        # Depot.  Either one is enough to make the mode legal.
        if self._repair_slots or (self._damaged_vehicle_slots
                                  and self._depot_slot() is not None):
            mask["mode"][int(CommandMode.REPAIR)] = 1

        self._check_settled()
        self._resolve_produce_probe()
        my_slots = self._owned_building_slots()
        queued, promised = self._production_backlog()
        bank = int(self._money) - promised
        for item_id, item in self.items.items():
            if not 0 <= item_id < len(mask["item_id"]):
                continue
            if item.forbidden_here:
                continue
            if int(item.pointer_self) in queued:
                continue
            if not item.cost or int(item.cost) > bank:
                # A type with no cost is not for sale at all.  rulesmd gives the
                # engine's own junk entries `Cost=0` (TRUCKA, PTRUCK) or no Cost
                # at all (DeathDummy) alongside `TechLevel=-1`, and the old
                # price-only test read that as free: the 2026-10-21 probe pressed
                # Truck / DeathDummy / YDUM / ZZZ Useless as if they were units.
                continue
            if not item.prerequisites:
                # Nothing declares how it is made, so no factory can make it.
                # Exactly 51 rulesmd types pair `Cost>0` with an empty
                # `Prerequisite=` -- the civilians (CIV1..CIVSF), the animals
                # (COW, ALL, HORV), the heroes (VLADIMIR, PENTGEN, PRES), the
                # projectile types (V3ROCKET, CMISL), the three starting
                # construction yards and the Easy/Normal/Difficult dummy
                # sections.  The 2026-10-21 confirmation batch bought eight of
                # them in id-cheapest order and got one refused press after
                # another, because every real unit does declare a prerequisite
                # (E1=GAPILE, GGI=GAPILE, ENGINEER=Barracks, HTNK=NAWEAP).
                continue
            if item_id in self.illegal_items or \
                    not self._prerequisites_met(item, my_slots):
                continue
            mask["item_id"][item_id] = 1
            if 0 <= int(item.kind) < len(mask["queue"]):
                mask["queue"][int(item.kind)] = 1
        if mask["item_id"].any():
            mask["mode"][int(CommandMode.PRODUCE)] = 1
            mask["mode"][int(CommandMode.BUILD)] = 1

        self._mask_cells(mask)
        self.mask = mask

    def _mask_cells(self, mask: dict[str, np.ndarray]) -> None:
        width = min(int(self._map_width), len(mask["target_x"]))
        height = min(int(self._map_height), len(mask["target_y"]))
        if width <= 0 or height <= 0:
            return
        # x and y are independent categorical heads, so per-axis masks cannot
        # encode a blocked (x,y) pair.  Keep the in-bounds product available
        # here and reject an individually blocked pair in translate().
        mask["target_x"][:width] = 1
        mask["target_y"][:height] = 1

    # ------------------------------------------------------------ dispatch
    def translate(self, action: CommanderAction,
                  generation: Optional[int] = None) -> dict:
        """Resolve and enqueue one action.

        Returns a serializable result and never raises for an invalid or stale
        policy action.  Callers should log ``rejected`` rather than silently
        substituting an unrelated command.
        """
        if self.snapshot is None:
            return self._reject("no snapshot")
        if generation is not None and int(generation) != self.generation:
            return self._reject("stale snapshot generation")
        errors = action.validate()
        if errors:
            return self._reject("; ".join(errors))
        if not masked_valid(self.mask, action):
            return self._reject("masked action")

        mode = int(action.mode)
        if mode == int(CommandMode.NOOP):
            return {"ok": True, "commands": 0, "rejected": 0,
                    "reason": "noop", "seqs": [],
                    "generation": self.generation}
        if mode == int(CommandMode.REPAIR):
            try:
                return self._repair(action)
            except Exception as exc:                   # noqa: BLE001
                return self._reject(f"{type(exc).__name__}: {exc}")
        units = self._select_units(
            action, self._deploy_slots if mode == int(CommandMode.DEPLOY)
            else self._mobile_slots)
        if not units and mode not in (int(CommandMode.PRODUCE),
                                      int(CommandMode.BUILD)):
            return self._reject("no selected units")

        try:
            if mode in (int(CommandMode.MOVE),):
                return self._move(units, action)
            if mode in (int(CommandMode.DEFEND), int(CommandMode.RETREAT),
                        int(CommandMode.SCOUT)):
                return self._attack_move(units, action, mode)
            if mode == int(CommandMode.ATTACK):
                return self._attack(units, action)
            if mode == int(CommandMode.DEPLOY):
                return self._deploy(units)
            if mode == int(CommandMode.HARVEST):
                return self._harvest(units, action)
            if mode == int(CommandMode.RETURN):
                return self._return(units, action)
            if mode in (int(CommandMode.PRODUCE), int(CommandMode.BUILD)):
                return self._produce(action)
        except Exception as exc:                       # noqa: BLE001
            return self._reject(f"{type(exc).__name__}: {exc}")
        return self._reject("unhandled mode")

    dispatch = translate

    def _is_miner_type(self, type_ptr: int) -> bool:
        """The catalog name is the only harvester marker the bridge exposes."""
        for item in self.items.values():
            if int(item.pointer_self) == int(type_ptr):
                return "miner" in str(item.name).lower()
        return False

    def _is_dog_type(self, type_ptr: int) -> bool:
        """Attack dogs are pickets: zero damage to every vehicle armour."""
        for item in self.items.values():
            if int(item.pointer_self) == int(type_ptr):
                return "attack dog" in str(item.name).lower()
        return False

    def _select_units(self, action: CommanderAction,
                      pool: Optional[list[int]] = None) -> list[int]:
        """Resolve a group selector against the slots the mode can order.

        ``pool`` defaults to the mobile slots; DEPLOY passes the deployable
        ones because a deployed object is exactly the case that mode has to
        reach.

        Harvesters are dropped here, at the one place every executed order
        resolves its units, rather than rule by rule in whatever policy is
        running: the drive-to-ore / load / drive-to-refinery / sell cycle is the
        engine's and *any* order re-targets the vehicle out of it.  Measured on
        2026-10-21 -- 555 hand-issued RETURNs with cargo frozen at 12.0, 126 of
        300 decisions pressing HARVEST on holds already full at 20.0, and one
        DEFEND answering a group that expanded to VEHICLES leaving the only
        miner parked on mission 2 while money went flat at 9100 for 450
        decisions.  A mode that reaches nothing but harvesters therefore selects
        no units and is refused, which is the point.
        """
        candidates = self._mobile_slots if pool is None else pool
        candidates = [s for s in candidates
                      if not self._is_miner_type(int(self._objects[s, 1]))]
        # A vehicle on its way to the depot stays out of every order until the
        # pad is done with it; otherwise the next group order re-targets it and
        # it never arrives (r37: 15 accepted docks, 0 arrivals).
        if self._dock_until:
            candidates = [s for s in candidates
                          if int(self._objects[s, 0]) not in self._dock_until]
        # The two-dog picket is for scouting and engineer duty only.  An ALL
        # attack group would otherwise walk it into the tanks, where its
        # Verses are 0, and the player's rule is explicit about the dog's
        # whole job (2026-10-22).
        if int(action.mode) == int(CommandMode.ATTACK):
            candidates = [s for s in candidates
                          if not self._is_dog_type(int(self._objects[s, 1]))]
        group = int(action.group)
        if group == int(GroupMode.SLOT):
            slot = int(action.unit_slot)
            return [slot] if slot in candidates else []
        if group == int(GroupMode.ALL):
            return list(candidates)
        want = (int(QueueKind.INFANTRY) if group == int(GroupMode.INFANTRY)
                else int(QueueKind.VEHICLE))
        return [s for s in candidates
                if self._kind_for_type(int(self._objects[s, 1])) == want]

    def _pointers(self, slots: list[int]) -> list[int]:
        return [int(self._objects[s, 0]) for s in slots
                if int(self._objects[s, 0])]

    def _cell(self, x: int, y: int) -> tuple[int, int, int]:
        return (int(x) * 256 + 128, int(y) * 256 + 128, 0)

    def _target_cell(self, action: CommanderAction
                     ) -> Optional[tuple[int, int]]:
        if action.target_x >= 0 and action.target_y >= 0:
            return int(action.target_x), int(action.target_y)
        return self._base_cell

    def _cell_valid(self, cell: tuple[int, int]) -> bool:
        x, y = int(cell[0]), int(cell[1])
        if x < 0 or y < 0 or x >= self._map_width or y >= self._map_height:
            return False
        if self._passable is not None:
            if y >= self._passable.shape[0] or x >= self._passable.shape[1]:
                return False
            if not bool(self._passable[y, x]):
                return False
        if self.require_known_cells and self._known_cells is not None:
            if y >= self._known_cells.shape[0] or \
                    x >= self._known_cells.shape[1]:
                return False
            if not bool(self._known_cells[y, x]):
                return False
        return True

    def _order_cell_ok(self, cell: tuple[int, int]) -> bool:
        """True when an order may name this cell.

        Known cells keep the passability guard; unknown cells are accepted so
        a click into the shroud reaches the engine instead of being refused by
        terrain the player has never seen.  Rule-side target selection keeps
        using ``_cell_valid`` (true passability) -- that is the privileged
        teacher choosing a cell, not the executor filtering the player's click.
        """
        x, y = int(cell[0]), int(cell[1])
        if x < 0 or y < 0 or x >= self._map_width or y >= self._map_height:
            return False
        if self._known_cells is not None:
            if y >= self._known_cells.shape[0] or \
                    x >= self._known_cells.shape[1]:
                return False
            if not bool(self._known_cells[y, x]):
                return True
        return self._cell_valid(cell)

    def _nearest_passable(self, origin: tuple[int, int],
                          radius: int = 32) -> Optional[tuple[int, int]]:
        """Resolve a semantic guard point without guessing through walls."""
        ox, oy = int(origin[0]), int(origin[1])
        for r in range(0, radius + 1):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    cell = (ox + dx, oy + dy)
                    if self._cell_valid(cell):
                        return cell
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    cell = (ox + dx, oy + dy)
                    if self._cell_valid(cell):
                        return cell
        return None

    def _nearest_open(self, origin: tuple[int, int],
                      blocked: set[tuple[int, int]],
                      radius: int = 6) -> Optional[tuple[int, int]]:
        """Passable cell that no structure occupies, nearest to ``origin``."""
        ox, oy = int(origin[0]), int(origin[1])
        for r in range(0, radius + 1):
            for dx in range(-r, r + 1):
                for dy in (-r, r):
                    cell = (ox + dx, oy + dy)
                    if cell not in blocked and self._cell_valid(cell):
                        return cell
            for dy in range(-r + 1, r):
                for dx in (-r, r):
                    cell = (ox + dx, oy + dy)
                    if cell not in blocked and self._cell_valid(cell):
                        return cell
        return None

    def _move(self, units: list[int], action: CommanderAction) -> dict:
        cell = self._target_cell(action)
        if cell is None:
            return self._reject("missing target cell")
        if not self._order_cell_ok(cell):
            return self._reject("target cell is not passable")
        x, y, z = self._cell(*cell)
        seq = self.fs.enqueue_unit_order(
            NATIVE_MOVE, self._pointers(units), x=x, y=y, z=z,
            has_coordinates=True)
        return self._result(seq, 1, "move")

    def _is_depot_type(self, type_ptr: int) -> bool:
        """Service Depot by name: the catalog carries the engine id (GADEPT)."""
        return any(int(item.pointer_self) == int(type_ptr)
                   and "depot" in str(item.name).lower()
                   for item in self.items.values())

    def _depot_slot(self) -> Optional[int]:
        for slot in self.own_building_slots:
            if self._is_depot_type(int(self._objects[slot, 1])):
                return slot
        return None

    def _own_building_at(self, cell: tuple[int, int]) -> Optional[int]:
        want = (int(cell[0]), int(cell[1]))
        for slot in self.own_building_slots:
            if self._object_cell(slot) == want:
                return slot
        return None

    def _repair(self, action: CommanderAction) -> dict:
        """One repair order: the sidebar wrench, or a dock at the depot.

        ``group=SLOT`` names one damaged vehicle and the target cell is the
        Service Depot; the order is ``Mission::Repair`` with the depot as target,
        the mission whose engine handler drives a vehicle onto a UnitRepair
        building's pad (the pad charges per step and also lifts a terror drone;
        Enter is downgraded to a plain move and never docks -- r43).  Any other group names
        the damaged structure's own cell and presses the wrench (the repair
        network event a player's click sends).  Neither is an engineer: an
        engineer is a 500-credit unit consumed on entry, while the wrench is a
        mode that repairs over time for a per-step price.
        """
        if int(action.group) == int(GroupMode.SLOT):
            slot = int(action.unit_slot)
            if slot < 0 or slot >= len(self._objects) or \
                    slot not in self._damaged_vehicle_slots:
                return self._reject("repair: slot is not a damaged vehicle")
            ptr = int(self._objects[slot, 0])
            if ptr in self._dock_until:
                return self._reject("repair: vehicle already docked")
            if self._dock_until:
                # One vehicle at a time.  A second order would park the next
                # one outside the pad and keep it out of the army for nothing.
                return self._reject("repair: depot busy")
            depot = self._depot_slot()
            if depot is None:
                return self._reject("repair: no service depot")
            dc = self._object_cell(depot)
            park = (dc[0] + DOCK_CELL_OFFSET[0], dc[1] + DOCK_CELL_OFFSET[1])
            seq = self.fs.enqueue_unit_mission(
                NATIVE_MISSION_REPAIR, [ptr],
                has_coordinates=True,
                x=park[0] * 256 + 128,
                y=park[1] * 256 + 128,
                z=0,
                target_object=int(self._objects[depot, 0]))
            result = self._result(seq, 1, "repair-vehicle[%d,%d]" % park)
            if result.get("ok"):
                self._dock_until[ptr] = int(
                    (self.snapshot or {}).get("frame", 0) or 0)
                self._mobile_slots = [s for s in self._mobile_slots
                                      if s != slot]
            return result
        cell = self._target_cell(action)
        if cell is None:
            return self._reject("repair: missing building cell")
        if int(self._money) < REPAIR_CASH_FLOOR:
            return self._reject("repair: cash below floor")
        slot = self._own_building_at(cell)
        if slot is None or slot not in self._repair_slots:
            return self._reject("repair: no damaged structure there")
        ptr = int(self._objects[slot, 0])
        if ptr in self._wrench_on:
            return self._reject("repair: wrench already on")
        seq = self.fs.enqueue_unit_order(
            NATIVE_REPAIR, (), has_coordinates=False,
            target_object=ptr)
        result = self._result(seq, 1, "repair-building")
        if result.get("ok"):
            self._wrench_on[ptr] = (
                int((self.snapshot or {}).get("frame", 0) or 0),
                int(self._objects[slot, 5]))
        return result

    def _attack_move(self, units: list[int], action: CommanderAction,
                     mode: int) -> dict:
        cell = self._target_cell(action)
        if cell is None:
            return self._reject("missing target cell")
        if not self._order_cell_ok(cell):
            if mode in (int(CommandMode.DEFEND), int(CommandMode.RETREAT)):
                cell = self._nearest_passable(cell)
                if cell is None:
                    return self._reject("no passable guard cell")
            else:
                return self._reject("target cell is not passable")
        x, y, z = self._cell(*cell)
        seq = self.fs.enqueue_unit_order(
            NATIVE_ATTACK_MOVE, self._pointers(units), x=x, y=y, z=z,
            has_coordinates=True)
        name = CommandMode(mode).name.lower()
        return self._result(seq, 1, name)

    def _nearest_distance(self, units: list[int], tx: int,
                          ty: int) -> float:
        rows = self._objects[units]
        if not len(rows):
            return 1e9
        dx = rows[:, 3].astype(np.float64) / 256.0 - tx
        dy = rows[:, 4].astype(np.float64) / 256.0 - ty
        return float(np.sqrt(dx * dx + dy * dy).min())

    def _median_distance(self, units: list[int], tx: int,
                         ty: int) -> float:
        rows = self._objects[units]
        if not len(rows):
            return 1e9
        dx = rows[:, 3].astype(np.float64) / 256.0 - tx
        dy = rows[:, 4].astype(np.float64) / 256.0 - ty
        dists = np.sqrt(dx * dx + dy * dy)
        return float(np.median(dists))

    def _blocked_building_cells(self) -> set[tuple[int, int]]:
        """Cells a structure may stand on, for every on-map building.

        A click onto a cell a structure already occupies is accepted by the
        ring and then dropped by the engine -- the same silence that ate the
        yard's own far click (2026-10-23).  ``_cell_valid`` cannot see this:
        it reads terrain, and an occupied cell is passable terrain.  The
        +-2 box around each anchor covers every 2x2 and 3x3 footprint.
        """
        if self._blocked_gen == self.generation:
            return self._blocked_cells
        cells: set[tuple[int, int]] = set()
        for row in self._objects:
            if not int(row[6]) & OBJECT_IS_BUILDING:
                continue
            if int(row[6]) & OBJECT_IN_LIMBO:
                continue
            x = int(row[3]) // 256
            y = int(row[4]) // 256
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    cells.add((x + dx, y + dy))
        self._blocked_cells = cells
        self._blocked_gen = self.generation
        return cells

    def _approach_cell(self, tx: int, ty: int,
                       units: list[int]) -> tuple[int, int]:
        cx = float(self._objects[units, 3].astype(np.float64).mean()) / 256.0
        cy = float(self._objects[units, 4].astype(np.float64).mean()) / 256.0
        blocked = self._blocked_building_cells()
        best = None
        for r in (3, 4, 5, 6, 7, 8):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r:
                        continue
                    x, y = tx + dx, ty + dy
                    if (x, y) in blocked or not self._cell_valid((x, y)):
                        continue
                    d = (x - cx) ** 2 + (y - cy) ** 2
                    if best is None or d < best[0]:
                        best = (d, x, y)
            if best is not None:
                return best[1], best[2]
        return tx, ty

    def _path_field(self, tx: int, ty: int) -> Optional[np.ndarray]:
        """Ground steps to (tx, ty) for every passable cell, or None.

        ``_march_cell``'s local BFS answers "what is reachable in 24 steps",
        which on a map with a lake between the bases is only our own shore.
        This field is built once per target cell from the target outward over
        the whole passable grid, charging BLOCK_COST for every structure
        footprint, so a press can advance along the route the engine's own
        pathfinder would take regardless of how far round the water -- or our
        own base -- that route runs.
        """
        if self._passable is None:
            return None
        shape = np.shape(self._passable)
        tx, ty = int(tx), int(ty)
        # Structures are obstacles, not terrain: a field that walks over them
        # named routes straight through our own base, and the guided BFS (which
        # cannot step on a structure) then found only a 5-step improvement
        # inside 24 steps -- r56 env1 pressed the enemy yard six times and the
        # army moved five cells.  Key on the anchors as well: the passable grid
        # is rebuilt every snapshot, so an id() key never hits, and a structure
        # appearing invalidates the route.
        anchors = []
        for row in self._objects:
            if not int(row[6]) & OBJECT_IS_BUILDING:
                continue
            if int(row[6]) & OBJECT_IN_LIMBO:
                continue
            anchors.append((int(row[3]) // 256, int(row[4]) // 256))
        anchors.sort()
        key = (tx, ty, self.map_seq, tuple(anchors))
        cache = getattr(self, "_path_fields", None)
        if cache is None:
            cache = self._path_fields = {}
            order = self._path_field_order = []
        else:
            order = getattr(self, "_path_field_order", [])
        if key in cache:
            return cache[key]
        if not (0 <= ty < shape[0] and 0 <= tx < shape[1]):
            return None
        width = shape[1]
        limit_x = min(width, int(self._map_width))
        limit_y = min(shape[0], int(self._map_height))
        if not (0 <= tx < limit_x and 0 <= ty < limit_y):
            return
        if not bool(self._passable[ty, tx]):
            return
        cost = np.ones(shape, dtype=np.int32)
        for bx, by in anchors:
            x0, x1 = max(0, bx - 2), min(limit_x, bx + 3)
            y0, y1 = max(0, by - 2), min(limit_y, by + 3)
            cost[y0:y1, x0:x1] = BLOCK_COST
        # Dijkstra, not BFS: a footprint costs BLOCK_COST, so the route bends
        # round a base when the detour is cheaper but still reaches a target
        # that stands inside one (a hard wall left r57 env1 with thirty
        # reachable cells round the enemy yard and the straight line as its
        # only route).
        dist = np.full(shape, -1, dtype=np.int32)
        dist[ty, tx] = 0
        heap = [(0, ty * width + tx)]
        while heap:
            d, idx = heapq.heappop(heap)
            y, x = divmod(idx, width)
            if d != int(dist[y, x]):
                continue
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nx < 0 or ny < 0 or nx >= limit_x or ny >= limit_y:
                    continue
                if not bool(self._passable[ny, nx]):
                    continue
                nd = d + int(cost[ny, nx])
                if int(dist[ny, nx]) < 0 or nd < int(dist[ny, nx]):
                    dist[ny, nx] = nd
                    heapq.heappush(heap, (nd, ny * width + nx))
        cache[key] = dist
        order.append(key)
        while len(order) > 4:
            cache.pop(order.pop(0), None)
        return dist

    def _path_distance(self, units: list[int], tx: int,
                       ty: int) -> Optional[float]:
        """Median ground steps from the group to (tx, ty), None if unrouted."""
        field = self._path_field(tx, ty)
        rows = self._objects[units]
        if field is None or not len(rows):
            return None
        xs = rows[:, 3].astype(np.int64) // 256
        ys = rows[:, 4].astype(np.int64) // 256
        height, width = field.shape
        ok = (xs >= 0) & (ys >= 0) & (xs < width) & (ys < height)
        if not ok.any():
            return None
        d = [self._field_at(field, int(x), int(y))
             for x, y in zip(xs[ok], ys[ok])]
        d = [v for v in d if v >= 0]
        if not d:
            return None
        return float(np.median(d))

    @staticmethod
    def _field_at(field: np.ndarray, x: int, y: int) -> int:
        """Field value, borrowing from the neighbours when (x, y) is a footprint.

        The obstacle box is a conservative +-2 around every structure anchor, so
        a unit standing next to its own building is "inside" a footprint and the
        field there is -1.  Dropping those units would hide most of a clumped
        army from the route measurement; one step out of the box is the honest
        reading.
        """
        shape = field.shape
        if 0 <= y < shape[0] and 0 <= x < shape[1] and int(field[y, x]) >= 0:
            return int(field[y, x])
        best = -1
        for ny in range(max(0, y - 2), min(shape[0], y + 3)):
            for nx in range(max(0, x - 2), min(shape[1], x + 3)):
                v = int(field[ny, nx])
                if v >= 0 and (best < 0 or v + 1 < best):
                    best = v + 1
        return best

    def _march_cell(self, tx: int, ty: int, units: list[int]
                    ) -> tuple[int, int, int]:
        """The farthest reachable cell toward (tx, ty) within MARCH_CELLS.

        ``_cell_valid`` answers "is this terrain walkable", not "can the army
        get there", and the engine treats the two differently: a far
        attack-move onto a walkable cell is accepted and then dropped, with
        every unit back in Guard.  env1 of the 6000-decision siege run
        (2026-10-23) pressed 55 units onto the ring cell (34,167) with
        ``ok=True cmds=1`` and ``d_army_med`` stayed 9.5 for the next 275
        decisions, missions 5/11 (Guard/AreaGuard), while the same teacher's
        recall orders to cells a few cells off moved up to 40 units at once.

        BFS over passable, unoccupied terrain from the army's median cell
        picks a destination the pathfinder has to accept, and caps the jump at
        MARCH_CELLS so a single press cannot ask for the whole map.  Returns
        ``(x, y, reached)``; ``reached`` is -1 when the terrain grid was
        unusable and 0 when the army is boxed in, both of which fall back to
        the old ring cell so the press still names something.
        """
        rows = self._objects[units]
        if not len(rows) or self._passable is None:
            x, y = self._approach_cell(tx, ty, units)
            return x, y, -1
        sx = int(round(float(np.median(rows[:, 3])) / 256.0))
        sy = int(round(float(np.median(rows[:, 4])) / 256.0))
        shape = np.shape(self._passable)
        if not (0 <= sy < shape[0] and 0 <= sx < shape[1]):
            x, y = self._approach_cell(tx, ty, units)
            return x, y, -1
        if not self._cell_valid((sx, sy)):
            near = self._nearest_passable((sx, sy), radius=8)
            if near is not None:
                sx, sy = near
        blocked = self._blocked_building_cells()
        if (sx, sy) in blocked:
            near = self._nearest_open((sx, sy), blocked, radius=6)
            if near is not None:
                sx, sy = near
        field = self._path_field(tx, ty)
        start_key = (self._field_at(field, sx, sy)
                     if field is not None else -1)
        if field is not None and start_key > 0:
            # Guided local search: the full-map field says which way the route
            # goes, and this BFS only decides which reachable cell inside
            # MARCH_CELLS steps is furthest along it.  A plain downhill walk
            # is not enough -- r55 env1 pressed the yard every decision for 500
            # decisions with the army 14-16 cells from home and `-p69` never
            # moving: the first downhill cell was our own building, so the walk
            # broke immediately and re-named the army's own cell.
            x, y = sx, sy
            best_key = start_key
            best = (sx, sy)
            limit = int(MARCH_CELLS)
            limit_x = min(field.shape[1], int(self._map_width))
            limit_y = min(field.shape[0], int(self._map_height))
            seen = {(sx, sy)}
            q = deque([(sx, sy, 0)])
            while q:
                x, y, k = q.popleft()
                if k >= limit:
                    continue
                for nx, ny in ((x + 1, y), (x - 1, y),
                               (x, y + 1), (x, y - 1)):
                    if nx < 0 or ny < 0 or nx >= limit_x or ny >= limit_y:
                        continue
                    if (nx, ny) in seen:
                        continue
                    if not bool(self._passable[ny, nx]):
                        continue
                    fv = int(field[ny, nx])
                    if fv < 0:
                        continue
                    seen.add((nx, ny))
                    # Explore *through* our own footprint (the field already
                    # charges for it) but never name an occupied cell: a base
                    # ring seal otherwise stops the march one cell out.
                    if (nx, ny) not in blocked and fv < best_key:
                        best_key = fv
                        best = (nx, ny)
                    q.append((nx, ny, k + 1))
            return best[0], best[1], int((field >= 0).sum())
        limit = int(MARCH_CELLS)
        seen = np.zeros(shape, dtype=bool)
        seen[sy, sx] = True
        q = deque([(sx, sy, 0)])
        best = (sx, sy)
        best_key = ((sx - tx) ** 2 + (sy - ty) ** 2, 0)
        reached = 1
        while q:
            x, y, d = q.popleft()
            key = ((x - tx) ** 2 + (y - ty) ** 2, d)
            if key < best_key:
                best_key = key
                best = (x, y)
            if d >= limit:
                continue
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if nx < 0 or ny < 0 or nx >= shape[1] or ny >= shape[0]:
                    continue
                if nx >= self._map_width or ny >= self._map_height:
                    continue
                if seen[ny, nx]:
                    continue
                if not bool(self._passable[ny, nx]) or (nx, ny) in blocked:
                    continue
                seen[ny, nx] = True
                reached += 1
                q.append((nx, ny, d + 1))
        if reached <= 1:
            x, y = self._approach_cell(tx, ty, units)
            return x, y, 0
        return best[0], best[1], reached

    def _attack(self, units: list[int], action: CommanderAction) -> dict:
        target_slot = int(action.target_slot)
        if 0 <= target_slot < len(self._objects):
            target_ptr = int(self._objects[target_slot, 0])
            if target_ptr:
                row = self._objects[target_slot]
                if int(row[2]) == self._own_house:
                    return self._reject("attack target is own object")
                if int(row[6]) & OBJECT_IS_BUILDING:
                    # A building does not move, and an object click stalls the
                    # group at the edge of a crowded base: probe1 (2026-10-22)
                    # stopped 7.8 cells from a Construction Yard with its health
                    # untouched, while an attack-move onto the *nearest*
                    # structure reached 1.0 cells and took a sentry gun
                    # 400 -> 107.  Attack-move to the cell and let the engine
                    # engage whatever stands in the way.
                    #
                    # The named cell also has to be one the engine can path to.
                    # env5 2026-10-23 (move_diag, siege_direct): from the base,
                    # an attack-move to the yard's own (occupied) cell was
                    # accepted and then dropped within 5 decisions -- every unit
                    # back in Guard and 300 decisions without movement -- while
                    # the same group ordered to a passable neighbour cell walked
                    # 37 -> 21 cells, and once within 17 cells the yard cell
                    # itself moved them 17 -> 9.5 with units entering
                    # Mission_Attack.  Far away, name the approach cell; close
                    # in, name the building.
                    tx, ty = self._object_cell(target_slot)
                    d_min = self._nearest_distance(units, tx, ty)
                    d_med = self._median_distance(units, tx, ty)
                    # Euclidean distance is not walkability: 15 cells can be
                    # the far shore of the lake.  Gate on the ground route.
                    route = self._path_distance(units, tx, ty)
                    if route is None:
                        route = d_med
                    reach = -2
                    if route > 14 and d_min > CONTACT_CELLS:
                        tx, ty, reach = self._march_cell(tx, ty, units)
                    x, y, z = self._cell(tx, ty)
                    seq = self.fs.enqueue_unit_order(
                        NATIVE_ATTACK_MOVE, self._pointers(units),
                        x=x, y=y, z=z, has_coordinates=True)
                    return self._result(
                        seq, 1, "attack-building-cell-n%d-dmin%d-dmed%d-c%d,%d-r%d-p%d"
                        % (len(units), round(d_min), round(d_med), tx, ty,
                           reach, round(route)))
                seq = self.fs.enqueue_unit_order(
                    NATIVE_ATTACK, self._pointers(units),
                    target_object=target_ptr, has_coordinates=False)
                return self._result(seq, 1, "attack-object")
        cell = self._target_cell(action)
        if cell is None:
            return self._reject("missing attack target")
        if not self._order_cell_ok(cell):
            return self._reject("target cell is not passable")
        x, y, z = self._cell(*cell)
        seq = self.fs.enqueue_unit_order(
            NATIVE_ATTACK_MOVE, self._pointers(units), x=x, y=y, z=z,
            has_coordinates=True)
        return self._result(seq, 1, "attack-cell")

    def _deploy(self, units: list[int]) -> dict:
        """Toggle the deployment state of the deployable units in a group.

        The engine's deploy command is a switch, not an entry point: measured
        2026-10-21 on a GI, opcode 1 sets ``SequenceAnim`` 0 -> 28 when idle and
        clears it back when already deployed.  A mixed group is legal (each
        object flips), and units without a rulesmd ``Deployer`` are dropped
        here so the command keeps one meaning for the policy and the reward
        accounting.
        """
        slots = [slot for slot in units if slot in self._deploy_slots]
        if not slots:
            return self._reject("no deployable unit in group")
        seq = self.fs.enqueue_unit_order(
            NATIVE_DEPLOY, self._pointers(slots), has_coordinates=False)
        self._deploy_frame = int((self.snapshot or {}).get("frame", 0) or 0)
        return self._result(seq, 1, "deploy")

    def _nearest_ore_cell(self) -> Optional[tuple[int, int]]:
        """Ore field closest to the own base, or None when the map has none.

        ``_ore_cells`` comes out of ``argwhere``, i.e. the top-left-most field
        on the map.  On 238x238 arctic_circle that is across the lake from the
        start, and a harvester sent there never arrives -- the reason the
        harvest line looked dead in the first teacher matches.
        """
        if self._ore_cells is None or not len(self._ore_cells):
            return None
        if self._base_cell is None:
            oy, ox = self._ore_cells[0]
            return int(ox), int(oy)
        bx, by = self._base_cell
        oy, ox = min(self._ore_cells,
                     key=lambda c: (int(c[1]) - bx) ** 2
                     + (int(c[0]) - by) ** 2)
        return int(ox), int(oy)

    def _harvest(self, units: list[int], action: CommanderAction) -> dict:
        cell = ((int(action.target_x), int(action.target_y))
                if action.target_x >= 0 and action.target_y >= 0 else None)
        if cell is None:
            cell = self._nearest_ore_cell()
        if cell is None:
            return self._reject("no ore target")
        if not self._cell_valid(cell):
            return self._reject("ore target cell is not passable")
        x, y, z = self._cell(*cell)
        seq = self.fs.enqueue_unit_mission(
            NATIVE_MISSION_HARVEST, self._pointers(units),
            x=x, y=y, z=z, has_coordinates=True)
        return self._result(seq, 1, "harvest")

    def _return(self, units: list[int], action: CommanderAction) -> dict:
        target_slot = int(action.target_slot)
        if target_slot not in self._refinery_slots:
            target_slot = self._refinery_slots[0] if self._refinery_slots \
                else -1
        if target_slot < 0:
            return self._reject("no own refinery")
        target_ptr = int(self._objects[target_slot, 0])
        seq = self.fs.enqueue_unit_mission(
            NATIVE_MISSION_RETURN, self._pointers(units),
            target_object=target_ptr, has_coordinates=False)
        return self._result(seq, 1, "return")

    def _already_producing(self, item) -> bool:
        """True when this item is already queued or waiting for placement.

        The engine rejects a duplicate start_production (code=1) and a policy
        that re-emits the same BUILD every decision otherwise starves the
        factory queue.
        """
        snap = self.snapshot
        if snap is None:
            return False
        if int(item.pointer_self) in self._production_backlog()[0]:
            return True
        # The one order neither the queue columns nor the limbo scan can show yet
        # is the press still being probed: the ring took the bytes, and the type
        # appears in ``factories[:,4:8]`` no earlier than the delivery, so without
        # this the following decisions read the button as free (buildprobe env1,
        # 2026-10-22: 25 presses of ``Allied Service Depot`` at 10-decision
        # spacing, one row frozen at progress 54 flags 2, money moved on the first
        # press only).  Gate it by *item id* -- never by "the yard row is busy",
        # which is how build4 env127 reached ``fac=1 busy=1 queued=1`` over a
        # complete six-structure base and had every building in the catalog
        # reported as already under construction for its last 322 decisions:
        # ``fac[1]`` is the *producing* building's pointer, not the ordered item's.
        if self._pending_press is not None and \
                int(self._pending_press[0]) == int(item.item_id):
            return True
        objects = np.asarray(snap.get("objects", np.zeros((0, 16),
                                                          dtype=np.uint32)),
                             dtype=np.uint32)
        factories = np.asarray(snap.get("factories", np.zeros((0, 8),
                                                              dtype=np.uint32)),
                               dtype=np.uint32)
        type_ptr = int(item.pointer_self)
        own = int(self._own_house)
        for row in objects:
            if int(row[2]) == own and int(row[1]) == type_ptr and \
                    int(row[6]) & OBJECT_IN_LIMBO:
                return True
        if factories.size == 0:
            return False
        type_by_ptr = {int(o[0]): int(o[1]) for o in objects if int(o[0])}
        for fac in factories:
            if int(fac[0]) != own:
                continue
            obj_ptr = int(fac[1])
            if obj_ptr and type_by_ptr.get(obj_ptr) == type_ptr:
                return True
        return False

    def _production_backlog(self) -> tuple[set[int], int]:
        """Types already waiting in my factory queues, and the credits they take.

        The queue is the missing sense organ for every money question here.  The
        engine charges a queued item when it is *delivered*, not when it is
        ordered, and it never refuses an extra slot, so a bank that has not been
        touched yet says nothing about what is already promised.  buildtrace env1
        (2026-10-22) pressed ``IFV`` on 584 of 1000 decisions while the queue
        columns grew one entry per press -- ``rows=[...,'0xd67ba60','0xd67ba60',
        '0xd67ba60','0x0']`` at step 44 -- the bank went 14200 -> 2 by decision
        800 and 46 vehicles came out of a single harvester's income.  Nothing in
        ``_already_producing`` saw those 584 presses: it matches limbo objects and
        the row pointer, and a queued type is neither.
        """
        snap = self.snapshot
        if snap is None:
            return set(), 0
        factories = np.asarray(snap.get("factories", np.zeros((0, 8),
                                                              dtype=np.uint32)),
                               dtype=np.uint32)
        queue = np.asarray(snap.get("factory_queue", np.zeros((0, 4),
                                                              dtype=np.uint32)),
                           dtype=np.uint32)
        if factories.size == 0 or queue.size == 0:
            return set(), 0
        own = int(self._own_house)
        queued: set[int] = set()
        promised = 0
        for row, pending in zip(factories[:, 0], queue):
            if int(row) != own:
                continue
            for type_ptr in pending:
                type_ptr = int(type_ptr)
                if not type_ptr:
                    continue
                queued.add(type_ptr)
                promised += int(self._cost_by_type.get(type_ptr, 0))
        return queued, promised

    def _limbo_count(self, type_ptr: int) -> int:
        """Own objects of this type waiting in the factory queue."""
        if self._objects.size == 0:
            return 0
        own = int(self._own_house)
        return int(((self._objects[:, 2] == own) &
                    (self._objects[:, 1] == int(type_ptr)) &
                    ((self._objects[:, 6] & OBJECT_IN_LIMBO) != 0)).sum())

    def _owned_building_slots(self) -> set[int]:
        """The ``[BuildingTypes]`` slots this house physically stands on.

        Prerequisite numbers are indexes into the building array, not type
        pointers: rulesmd ``[GAWEAP] Prerequisite=PROC,GAPILE,GACNST`` arrives as
        ``(-6, 3, 2)``, and BuildingTypes slot 3 is the Allied Barracks --
        ``ai/logs/techtree.txt`` resolves all 89 cost-bearing buildings through
        that table with zero unresolved slots.  Comparing the same numbers
        against type pointers rejects the whole catalog, which is exactly how the
        2026-10-21 confirm5 batch reached ``legal=0`` and never bought a unit.

        Walls and infantry never appear here, so only buildings can satisfy a
        prerequisite -- which also drops out the faction filter for free: a
        Soviet player owns slot 12 (Soviet Construction Yard), never slot 2.
        """
        if self._objects.size == 0:
            return set()
        return {self._building_slot[int(self._objects[slot, 1])]
                for slot in self._own_slots
                if int(self._objects[slot, 1]) in self._building_slot}

    def _group_slots(self, code: int) -> set[int]:
        """Building slots that satisfy one negative prerequisite group.

        ``PrerequisiteGroups`` reaches us as six int lists (power, factory,
        barracks, radar, tech, proc).  Whether their members are slots or type
        pointers is not documented, and the two spaces cannot collide: a pointer
        is an address, a slot is 0..401.  So mapping every member through the
        pointer table and passing the rest through answers both cases with one
        rule, instead of betting the batch on one of them.
        """
        return {self._building_slot.get(int(member), int(member))
                for member in (self.prerequisite_map or {}).get(code, ())}

    def _prerequisites_met(self, item, my_slots: set[int]) -> bool:
        """Whether I own everything this item asks for.

        Follows pyra2yr.util.check_preq_list: a non-negative entry is a building
        slot I must own, a negative one is a group (power, factory, barracks,
        radar, tech, proc) from the engine's PrerequisiteGroups -- whose members
        name the same buildings, so one set serves both tests.  A group the map
        cannot resolve is left to the produce probe rather than masking the whole
        catalog.
        """
        for raw in item.prerequisites:
            req = int(raw)
            if req >= 0:
                if req not in my_slots:
                    return False
            elif self.prerequisite_map is not None and \
                    not my_slots.intersection(self._group_slots(req)):
                return False
        return True

    def _arm_produce_probe(self, item) -> None:
        """Watch one accepted order for a sign the engine actually took it.

        ``commands > 0`` only says the shared-memory ring took the bytes.
        Measured 2026-10-21: the teacher pressed ``Allied Construction Vehicle``
        -- which is not buildable while a Construction Yard stands -- on every
        one of 1500 decisions.  Money never fell, nothing ever reached limbo,
        and every press still reported success, so the item mask kept offering
        it and no label could tell the policy the button was dead.
        """
        if self._pending_press is not None:
            return
        self._pending_press = (int(item.item_id), int(self._money),
                               PRODUCE_PROBE_DECISIONS, self._press_seq,
                               self._own_type_count(item.pointer_self))

    def _own_type_count(self, type_ptr: int) -> int:
        """Own objects of this type, in the factory or on the map.

        This is the one success signal harvesting cannot fake: a unit that
        leaves the queue raises it whether or not the bank moved.  target12
        banned Chrono Miner at step 2450 with three miners already alive,
        because every other purchase bumped ``_press_seq`` and the shared purse
        only fell 128 of the 1400 the order cost.
        """
        if self._objects.size == 0:
            return 0
        own = int(self._own_house)
        return int(((self._objects[:, 2] == own) &
                    (self._objects[:, 1] == int(type_ptr))).sum())

    def _queue_is_full(self) -> bool:
        """True when no own factory row has a slot left to accept an order.

        ``factory_queue`` carries four pending type pointers per factory row, and
        an order that does not fit is dropped without a trace.  fix4 env1 (
        2026-10-22) then banned ``Allied Service Depot``, ``Chrono Commando``,
        ``Chrono Ivan`` and ``Howitzer`` -- three of which bar1 had pressed over
        a hundred times that same day -- because their press landed in a full
        queue and no credit moved.  A dropped-for-no-room press says nothing about
        whether the *item* is buildable, so it must not feed the blacklist.

        Only my own rows can be full, though.  ``factories`` carries a row for
        every house that is producing right now, and build4 env127 (2026-10-22)
        measured what the old ``return bool(factories.size)`` fallthrough did with
        that: from step 250 to 450 the teacher pressed ``Chrono Ivan`` through
        twelve consecutive probe windows at ``fac=0 busy=0 queued=0`` -- not one
        row of mine existed -- so the loop never matched, the computer's own rows
        read as "my queue is full", the refusal was blamed on room instead of the
        item, the item was never blacklisted, and the same dead button was pressed
        on every decision after it while ``ready`` fell 10 -> 2 and the base was
        razed at step 771.
        """
        snap = self.snapshot
        if snap is None:
            return False
        factories = np.asarray(snap.get("factories", np.zeros((0, 8),
                                                              dtype=np.uint32)),
                               dtype=np.uint32)
        queue = np.asarray(snap.get("factory_queue", np.zeros((0, 4),
                                                              dtype=np.uint32)),
                           dtype=np.uint32)
        if factories.size == 0 or queue.size == 0:
            return False
        own = int(self._own_house)
        mine = [pending for row, pending in zip(factories[:, 0], queue)
                if int(row) == own]
        if not mine:
            return False
        return all(int((pending != 0).sum()) == len(pending) for pending in mine)

    def _has_own_factory_row(self) -> bool:
        """Whether my side currently has a producing factory at all.

        ``_queue_is_full`` answers False both for an idle factory and for a
        destroyed one; the probe must not read the second as "the button is
        dead".  A destroyed War Factory inside the 20-decision window would
        otherwise blacklist Grizzly for the rest of the match.
        """
        snap = self.snapshot
        if snap is None:
            return False
        factories = np.asarray(snap.get("factories", np.zeros((0, 8),
                                                              dtype=np.uint32)),
                               dtype=np.uint32)
        if factories.size == 0:
            return False
        return bool((factories[:, 0] == int(self._own_house)).any())

    def _check_settled(self) -> None:
        """Read back the engine's verdict on presses that raced the game thread.

        ``_result`` reads the ring slot right after publishing it, so at press
        time it usually sees EMPTY/RUNNING and records ``ok=True`` whatever the
        engine goes on to decide.  The verdict lands one game tick later: the
        PRODUCE case of phaseprobe_commands_game.cpp returns
        ``30 + static_cast<int>(CanBuildResult)``, where 0 is
        ``Unbuildable`` -- remove the cameo, permanently -- and -1 is
        ``TemporarilyUnbuildable`` -- black out the cameo, i.e. money, power or
        a prerequisite missing right now.  Only 30 is a verdict on the button:
        [DOG] is forbidden to an Allied house, Chrono Ivan waits for stolen
        Soviet tech, and both come back 30 on every press forever, so the item
        is blacklisted on the first press instead of never.  29 must not ban
        anything: the same button is legal a minute later.  Units only, same
        rule as ``_resolve_produce_probe`` -- a structure can sit at its
        BuildLimit, or lose and regain a prerequisite, without its button
        having died.  A settled OK proves the button is not dead, which keeps
        a pressed-but-not-yet-delivered item off the blacklist.
        """
        if not self._unsettled:
            return
        read_state = getattr(self.fs, "command_state", None)
        keep: list[list[int]] = []
        for entry in self._unsettled:
            seq, item_id, age = entry
            info = read_state(seq) if read_state is not None else {}
            state = (int(info.get("state") or 0)
                     if int(info.get("seq") or 0) == int(seq) else -1)
            if state == CMD_STATE_ERROR:
                code = int(info.get("code") or 0)
                item = self.items.get(item_id)
                if code == PRODUCE_UNBUILDABLE_CODE and item is not None and \
                        int(item.kind) != int(QueueKind.BUILDING) and \
                        item_id not in self.illegal_items:
                    self.illegal_items.add(item_id)
                    print("ADAPTER_ABI_BAN item=%s seq=%d code=%d" % (
                        item.name, seq, code), flush=True)
                continue
            if state == CMD_STATE_OK:
                self._produced_items.add(item_id)
                continue
            if state < 0:
                continue  # slot recycled by a later command; verdict is gone
            entry[2] = age + 1
            if entry[2] < SETTLE_MAX_AGE:
                keep.append(entry)
        self._unsettled = keep

    def _resolve_produce_probe(self) -> None:
        if self._pending_press is None:
            return
        item_id, money0, left, seq0, count0 = self._pending_press
        item = self.items.get(item_id)
        if item is None:
            self._pending_press = None
            return
        # Evidence has to belong to this order.  A shared purse falls whenever
        # any other purchase is delivered, and target11 (2026-10-22) showed what
        # that costs: the Chrono Ivan probe cleared on somebody else's spending
        # on virtually every decision, so a button the engine never fires was
        # pressed 401 times in one match (343 / 279 in the other arms), and each
        # window it stayed pending also blocked every expansion order behind it.
        # Queue/limbo entries name the type itself and need no attribution; so
        # does a rise in the count of our own objects of that type, which is how
        # a fast unit that already left the queue still proves the button works.
        if self._limbo_count(item.pointer_self) or \
                int(item.pointer_self) in self._production_backlog()[0] or \
                self._own_type_count(item.pointer_self) > count0 or \
                (self._press_seq == seq0 and int(self._money) < money0):
            self._produced_items.add(item_id)
            self._probe_fails.pop(item_id, None)
            self._pending_press = None
            return
        if left <= 0:
            # A structure is paid in instalments while it rises and income can
            # hide them; there is no queue row for the construction yard, so a
            # quiet credit window proves nothing.  target11 banned Allied Ore
            # Refinery / War Factory / Service Depot this way (money0 11445 ->
            # money 11505) and then could not rebuild the razed refinery or
            # factory for the rest of the match.  Only units are blacklisted.
            if int(item.kind) == int(QueueKind.BUILDING):
                self._pending_press = None
                return
            full = self._queue_is_full()
            # No own factory row at all means the factory is gone, not the
            # button: burning Grizzly out of the catalog for the rest of a
            # match because the War Factory died inside the probe window
            # would leave the army with infantry only.
            if full or not self._has_own_factory_row() or \
                    item_id in self._produced_items:
                self._pending_press = None
                return
            fails = self._probe_fails.get(item_id, 0) + 1
            if fails < PRODUCE_PROBE_FAILS:
                # Re-arm on the same button with a fresh bank and count.  One
                # refused press while the factory is busy is not a dead button;
                # target12 lost four core units to a single quiet window each.
                self._probe_fails[item_id] = fails
                self._pending_press = (
                    item_id, int(self._money), PRODUCE_PROBE_DECISIONS,
                    self._press_seq,
                    self._own_type_count(item.pointer_self))
                return
            self._probe_fails.pop(item_id, None)
            self.illegal_items.add(item_id)
            # One line per permanent ban: bar1 (2026-10-22) reached
            # ``illegal=6`` and never came down, and the only two structural
            # presses in the whole episode were both made while every factory
            # row was busy -- an order that queues behind another is taken,
            # not refused, so the money window must not call it dead.
            print("ADAPTER_BAN item=%s cost=%d money0=%d money=%d qfull=%d "
                  "fails=%d" % (item.name, int(item.cost), money0,
                                int(self._money), int(full), fails), flush=True)
            self._pending_press = None
            return
        self._pending_press = (item_id, money0, left - 1, seq0, count0)

    def legality_debug(self, limit: int = 10) -> tuple[int, list[str], list[str]]:
        """Why catalog items are or are not offered, in one line each.

        Three rounds of this bug were diagnosed from bare item ids, and every
        wrong guess cost a real match.  Returns the accepted count, the first
        ``limit`` rejections as ``kind/name/cost/prereq -> reason``, and the
        building slots this house owns -- the things a prerequisite can match.
        """
        my_slots = self._owned_building_slots()
        queued, promised = self._production_backlog()
        free = int(self._money) - promised
        accepted = 0
        rejected: list[str] = []
        for item_id, item in sorted(self.items.items()):
            why = None
            if int(item.pointer_self) in queued:
                why = "already queued"
            elif not item.cost:
                why = "cost=0"
            elif int(item.cost) > free:
                why = "cost>%d(spent %d of %d)" % (
                    free, int(self._money) - free, int(self._money))
            elif not item.prerequisites:
                why = "no-prerequisite"
            elif item_id in self.illegal_items:
                why = "blacklisted"
            else:
                for raw in item.prerequisites:
                    req = int(raw)
                    if req >= 0:
                        if req not in my_slots:
                            why = "need slot %d(%s)" % (
                                req, self._building_name.get(req, "?"))
                    elif self.prerequisite_map is None:
                        continue
                    else:
                        grp = self._group_slots(req)
                        if not my_slots.intersection(grp):
                            why = "need group %d(%s)" % (
                                req, ",".join(sorted(
                                    str(self._building_name.get(g, g))
                                    for g in grp)[:4]))
                    if why:
                        break
            if why is None:
                accepted += 1
            elif len(rejected) < limit:
                rejected.append("%s/%s/%s(%s)->%s" % (
                    int(item.kind), item.name[:16], item.cost,
                    ",".join(str(int(p)) for p in item.prerequisites[:3]),
                    why))
        return accepted, rejected, sorted(
            "%d:%s" % (slot, self._building_name.get(slot, "?"))
            for slot in my_slots)

    def _produce(self, action: CommanderAction) -> dict:
        item = self.items.get(int(action.item_id))
        if item is None:
            return self._reject("unknown item")
        if int(action.queue) not in (int(QueueKind.ANY), int(item.kind)):
            return self._reject("item/queue mismatch")
        if int(action.mode) == int(CommandMode.BUILD) and \
                int(item.kind) != int(QueueKind.BUILDING):
            return self._reject("BUILD requires building item")
        if self._already_producing(item):
            return {"ok": True, "commands": 0, "rejected": 0,
                    "reason": "already-producing", "seqs": [],
                    "generation": self.generation}
        if self._is_dog_type(item.pointer_self) and \
                self.dog_presses >= DOG_PRESS_CAP:
            return self._reject("dog-cap")
        ptr, array_index, rtti = item.command()
        seq = self.fs.enqueue_produce(ptr, array_index, rtti)
        if seq:
            self._press_seq += 1
            if self._is_dog_type(item.pointer_self):
                self.dog_presses += 1
            self._unsettled.append([int(seq), int(item.item_id), 0])
            self._arm_produce_probe(item)
        return self._result(seq, 1, "produce")

    def _result(self, seq: int, commands: int, reason: str) -> dict:
        if not seq:
            return self._reject("command ring rejected " + reason)
        # The ring's state is written by the game thread when it drains the
        # slot.  Reading it here cannot see a command that will fail later, but
        # it does catch the case where the engine has already rejected this
        # sequence (execute_fast_command returns 90 when perform() throws on a
        # missing/limbo object), instead of recording ok=True from the enqueue
        # alone.  Only a settled ERROR is treated as final: EMPTY/RUNNING stay
        # ok, because this read races the game tick.  Offline doubles need not
        # expose the ring reader.
        read_state = getattr(self.fs, "command_state", None)
        info = read_state(seq) if read_state is not None else {}
        if int(info.get("seq") or 0) == int(seq) and \
                int(info.get("state") or 0) == CMD_STATE_ERROR:
            return {"ok": False, "commands": 0, "rejected": 1,
                    "reason": "engine error %s code=%s" % (
                        reason, info.get("code")),
                    "seqs": [int(seq)],
                    "generation": self.generation}
        return {"ok": True, "commands": commands, "rejected": 0,
                "reason": reason, "seqs": [int(seq)],
                "generation": self.generation}

    def _reject(self, reason: str) -> dict:
        return {"ok": False, "commands": 0, "rejected": 1,
                "reason": reason, "seqs": [],
                "generation": self.generation}


class NativeCommanderAdapterV2:
    """v2 facade; repeat bins suppress duplicate commands between decisions."""

    def __init__(self, adapter: NativeCommanderAdapter) -> None:
        self.adapter = adapter
        self.last_action = None
        self.last_generation = 0
        self.remaining_repeat = 0
        self.v2_mask = None

    def observe(self, known_cells: Optional[np.ndarray] = None):
        self.v2_mask = self.adapter.observe_v2(known_cells=known_cells)
        return self.v2_mask

    def translate(self, action, generation: Optional[int] = None) -> dict:
        if generation is not None and int(generation) != self.adapter.generation:
            return self.adapter._reject("stale snapshot generation")
        if action.tuple() == self.last_action and self.remaining_repeat > 0:
            self.remaining_repeat -= 1
            return {"ok": True, "commands": 0, "rejected": 0,
                    "reason": "repeat-hold", "seqs": [],
                    "generation": self.adapter.generation}
        result = self.adapter.translate(action.to_v1(),
                                        generation=self.adapter.generation)
        if result["ok"]:
            from .commander_contract_v2 import RepeatBin
            self.last_action = action.tuple()
            self.last_generation = self.adapter.generation
            self.remaining_repeat = RepeatBin(int(action.repeat)).steps - 1
        return result
