"""The 12 macro actions of RA2Env and their executor.

Design borrowed from RA2_RL (docs/rl-survey.md section 2.3): instead of picking
individual units and target cells every frame, the agent chooses *what to do*:
build X, train Y, attack/defend/scout with everything. This keeps the action
space small enough for PPO to learn with a single-agent baseline.
"""
from __future__ import annotations

import asyncio
import os
import re
from enum import IntEnum
from typing import Any

import numpy as np

from . import ra2_types as T


class Action(IntEnum):
    NOOP = 0
    BUILD_POWER = 1
    BUILD_REFINERY = 2
    BUILD_BARRACKS = 3
    BUILD_WAR_FACTORY = 4
    TRAIN_INFANTRY = 5
    TRAIN_VEHICLE = 6
    ATTACK = 7
    DEFEND = 8
    SCOUT = 9
    HOLD = 10
    BUILD_RADAR = 11
    TRAIN_SPECIAL = 12       # country-exclusive unit (see docs/factions.md)
    REPAIR = 13              # repair damaged vehicles at a service depot
    SELL = 14                # sell the least useful building (cash + space)
    ENTER_TRANSPORT = 15     # load infantry into an IFV/transport if present


N_ACTIONS = len(Action)
BUILD_ACTIONS = {
    Action.BUILD_POWER: "power",
    Action.BUILD_REFINERY: "refinery",
    Action.BUILD_BARRACKS: "barracks",
    Action.BUILD_WAR_FACTORY: "war_factory",
    Action.BUILD_RADAR: "radar",
}
TRAIN_ACTIONS = {
    Action.TRAIN_INFANTRY: "infantry",
    Action.TRAIN_VEHICLE: "vehicle",
    Action.TRAIN_SPECIAL: "special",
}

# Actions that need a specific building/unit to exist before they are legal
REQUIRES_SERVICE_DEPOT = {Action.REPAIR}
REQUIRES_OWN_BUILDING = {Action.SELL}

# Round-26 A/B switch for the Prism chaining placement.  A control arm runs the
# pre-26 near/far argsort with the same build budget.
PRISM_GEO = os.environ.get("RA2_PRISM_GEO", "1") == "1"


def action_names() -> list[str]:
    return [a.name for a in Action]


def _prism_spot_order(spots, prisms, support_range: float = 8.0,
                      keep_out: float = 2.0):
    """Order candidate cells so a Prism Tower supports the standing ring.

    rulesmd `[PrismSupport]` Range=8 (rulesmd.ini:23847): a tower within 8 cells
    of another gains +150% damage per neighbour (up to 8).  A cell that lands
    inside that ring beats a naked one; cells closer than `keep_out` are
    demoted too (the tower's own footprint occupies them) and so are cells
    outside the ring.  Coordinates are in cells; `spots` is leptons at the
    call site and is divided by 256 first.
    """
    pts = np.asarray(spots, dtype=float)
    n = pts.shape[0] if pts.ndim else 0
    if prisms is None or len(prisms) == 0 or n == 0:
        return np.arange(n)
    # The placement query hands back (N,1,3) leptons and the standing towers
    # are [(x, y), ...] in cells, so the raw difference broadcasts as
    # (173,1,3) vs (1,1,2) and raises.  r26a env1 (2026-10-24) hit exactly that
    # from step 684 to 1020: the *first* Prism Tower placed (no tower stood, so
    # this helper was not consulted) and every later one crashed here, which is
    # why no arm ever held two towers.  Collapse both to (N, 2).
    pts = pts.reshape(n, -1)[:, :2]
    towers = np.asarray(prisms, dtype=float).reshape(len(prisms), -1)[:, :2]
    d = np.sqrt(((pts[:, None, :] - towers[None, :, :]) ** 2).sum(-1))
    nearest = d.min(axis=1)
    in_ring = (nearest >= keep_out) & (nearest <= support_range)
    score = np.where(in_ring, nearest, support_range + 100.0)
    return np.argsort(score, kind="stable")


def _support_spot_order(spots, base, support, ring: float = 4.5,
                        inner: float = 3.0, outer: float = 5.5):
    """Order cells for support structures: behind the defenses, not in front.

    A Service Depot or Battle Lab used to take the farthest free cell, the same
    rule as a refinery.  r43b/r44p rebuilt the depot four times on new anchors
    after it was shelled, and the lab always landed further out than the depot:
    the user's "the lab is built behind the depot" and "everything else is
    crammed in the back".  Support structures want the band just inside the
    defense ring (6.0 cells, see `_defense_spot_order`), so cells are ranked by
    distance to `ring` and penalised inside `inner` or outside `outer`; ties go
    to the cell farthest from the standing support buildings so the depot and
    the lab do not stack and the depot keeps its dock side clear.  `spots` is
    leptons, `base` is the yard's lepton coordinate, `support` is [(x, y), ...]
    in cells.
    """
    pts = np.asarray(spots, dtype=float)
    n = pts.shape[0] if pts.ndim else 0
    if n == 0:
        return np.arange(0)
    pts = pts.reshape(n, -1)[:, :2] / 256.0
    bx, by = float(base[0]) / 256.0, float(base[1]) / 256.0
    dist = np.hypot(pts[:, 0] - bx, pts[:, 1] - by)
    band = np.abs(dist - ring)
    band = np.where((dist < inner) | (dist > outer), band + 100.0, band)
    if support:
        spts = np.asarray(support, dtype=float).reshape(
            len(support), -1)[:, :2]
        spread = np.sqrt(
            ((pts[:, None, :] - spts[None, :, :]) ** 2).sum(-1)).min(axis=1)
    else:
        spread = np.zeros(n)
    return np.lexsort((-spread, band))


# Support structures with no weapon: they belong behind the defense ring rather
# than on the expanding frontier.  Names are the catalog's lowercased type
# names, the same ones `_defense_spot_order` matches against.
SUPPORT_NEEDLES = ("depot", "battle lab", "battlelab")


# Static defenses the base ring is built from.  Names come from the catalog,
# which reports engine ids lowercased ("[Vulcan]" -> "sentry gun").
DEFENSE_NEEDLES = ("pill box", "pillbox", "sentry gun", "sentrygun",
                   "prism tower", "prism cannon", "tesla coil", "flak cannon",
                   "gatling cannon")


def _defense_spot_order(spots, base, defenses, ring: float = 6.0,
                        keep_out: float = 3.0):
    """Order candidate cells so the defenses form a ring, not a pile.

    "Closest to the Construction Yard" is the same cell every time until it is
    occupied, so every emplacement landed on one side of the base (the user's
    read of the 2026-10-25 matches: two Prism Towers and a Pill Box in one
    corner, everything else crammed behind).  A defense covers the approach,
    so cells are ranked by the angular gap they leave in the standing ring and
    then by how close they sit to `ring` cells out.  `spots` is the (N,3) or
    (N,1,3) lepton query result; `base` is the yard's lepton coordinate;
    `defenses` is [(x, y), ...] in cells.
    """
    pts = np.asarray(spots, dtype=float)
    n = pts.shape[0] if pts.ndim else 0
    if n == 0:
        return np.arange(0)
    pts = pts.reshape(n, -1)[:, :2] / 256.0
    bx, by = float(base[0]) / 256.0, float(base[1]) / 256.0
    dx, dy = pts[:, 0] - bx, pts[:, 1] - by
    dist = np.hypot(dx, dy)
    angle = np.arctan2(dy, dx)
    gap = np.full(n, 2.0 * np.pi)
    if defenses:
        ring_pts = np.asarray(defenses, dtype=float).reshape(
            len(defenses), -1)[:, :2]
        ring_ang = np.arctan2(ring_pts[:, 1] - by, ring_pts[:, 0] - bx)
        raw = np.abs(angle[:, None] - ring_ang[None, :])
        gap = np.minimum(raw, 2.0 * np.pi - raw).min(axis=1)
    band = np.abs(dist - ring)
    # A cell on top of the yard's own footprint cannot be clicked, and one
    # beyond twice the ring radius covers nothing the base needs covered.
    band = np.where((dist < keep_out) | (dist > ring * 2.0), band + 100.0,
                    band)
    return np.lexsort((band, -gap))


class ActionExecutor:
    """Turns an Action into game commands via the pyra2yr ExManager."""

    def __init__(self, manager) -> None:
        self.M = manager
        self.sm = manager.state          # pyra2yr StateManager (has query_type_class)
        # P2b fast-command mode: per-step commands are dispatched without
        # waiting for their result (result codes were only used for logging).
        self.fast_cmd = os.environ.get("RA2YRCPP_FASTCMD") == "1"
        # Set by RA2Env after the shared-memory snapshot is open.  When this
        # is present, high-frequency commands go through the lock-free ring
        # instead of a WebSocket round-trip.
        self.fs = None
        # object pointer -> placement attempts. Hammering PlaceBuilding on the
        # same object corrupts the game's internal state and ends in an access
        # violation at 0x00000000 (seen in EXCEPT_CNCNET.TXT, crash 0x004F78C8).
        self._place_attempts: dict[int, int] = {}
        # type pointer -> lowercased name, filled on the first placement call.
        # Type classes cannot change inside a process, so one scan is enough.
        self._place_type_names: dict[int, str] = {}

    def _send(self, coro, what: str) -> dict:
        """Fire-and-forget a command: never block the RL step on its result."""
        task = asyncio.ensure_future(coro)

        def _done(t):
            try:
                if not t.cancelled():
                    t.exception()
            except Exception:
                pass

        task.add_done_callback(_done)
        return {"ok": True, "msg": f"{what} (async)"}

    def attach_faststate(self, fs) -> None:
        self.fs = fs

    @staticmethod
    def _unit_ptrs(units) -> list[int]:
        return [int(o.pointer_self) for o in units
                if getattr(o, "pointer_self", 0)]

    def _fast_unit_order(self, action: int, units, *, x: int = 0,
                         y: int = 0, z: int = 0,
                         has_coordinates: bool = True,
                         what: str = "") -> dict | None:
        if not self.fast_cmd or self.fs is None:
            return None
        seq = self.fs.enqueue_unit_order(
            action, self._unit_ptrs(units), x=x, y=y, z=z,
            has_coordinates=has_coordinates,
        )
        if not seq:
            return None
        return {"ok": True, "msg": f"{what} (shm seq={seq})"}

    # ---------------- masking -------------------------------------------
    def mask(self, state: Any) -> np.ndarray:
        m = np.zeros(N_ACTIONS, dtype=np.int8)
        m[Action.NOOP] = 1
        if state is None or state.current_frame == 0:
            return m
        me = T.my_house(state)
        if me is None or me.defeated:
            return m

        conyard = T.my_conyard(state, self.sm)
        units = T.my_units(state)
        enemies = T.enemy_objects(state)

        if conyard is not None:
            fk = T.faction_key(me.faction)
            for act, key in BUILD_ACTIONS.items():
                t = T.find_type(self.sm, T.BUILDINGS[fk][key])
                if t is not None and me.money >= t.cost:
                    m[act] = 1
        if units:
            m[Action.DEFEND] = 1
            m[Action.SCOUT] = 1
            m[Action.HOLD] = 1
            if enemies:
                m[Action.ATTACK] = 1
        # repair: needs a service depot AND damaged units
        try:
            depot = T.find_type(self.sm, r"Service\s+Depot")
            if depot is not None and any(
                    o.pointer_technotypeclass == depot.pointer_self
                    and o.pointer_house == me.self for o in state.objects):
                if any(o.health < 250 for o in units):
                    m[Action.REPAIR] = 1
        except Exception:
            pass
        # SELL is implemented but disabled for now: an untrained policy spams
        # it (we saw "sold 1 structure" every few steps, dismantling its own
        # base). Re-enable once the reward penalises lost structures.
        m[Action.SELL] = 0
        # load infantry into a transport, if one exists
        if units:
            try:
                pat = re.compile(r"IFV|Multigunner|Amphibious\s+Transport",
                                 re.I)
                for o in T.my_objects(state):
                    for t in self.sm.query_type_class(p=".+"):
                        if t.pointer_self == o.pointer_technotypeclass and \
                                pat.search(t.name):
                            m[Action.ENTER_TRANSPORT] = 1
                            raise StopIteration
            except StopIteration:
                pass
            except Exception:
                pass
        return m

    # ---------------- execution -----------------------------------------
    async def execute(self, action: int, state: Any) -> dict:
        """Run one macro action; returns info dict (never raises)."""
        try:
            a = Action(int(action))
        except ValueError:
            return {"ok": False, "msg": "bad action"}
        if a == Action.NOOP:
            return {"ok": True, "msg": "noop"}
        if state is None:
            return {"ok": False, "msg": "no state"}

        me = T.my_house(state)
        if me is None:
            return {"ok": False, "msg": "no player"}
        fk = T.faction_key(me.faction)
        units = T.my_units(state)

        try:
            if a in BUILD_ACTIONS:
                return await self._build(state, fk, BUILD_ACTIONS[a])
            if a in TRAIN_ACTIONS:
                return await self._train(state, fk, TRAIN_ACTIONS[a])
            if a == Action.ATTACK:
                return await self._attack(state, units)
            if a in (Action.DEFEND,):
                return await self._defend(state, units)
            if a == Action.SCOUT:
                return await self._scout(state, units)
            if a == Action.HOLD:
                return await self._hold(units)
            if a == Action.REPAIR:
                return await self._repair(state, fk)
            if a == Action.SELL:
                return await self._sell(state)
            if a == Action.ENTER_TRANSPORT:
                return await self._enter_transport(state, units)
        except asyncio.TimeoutError:
            return {"ok": False, "msg": "timeout"}
        except Exception as e:                     # noqa: BLE001
            return {"ok": False, "msg": f"{type(e).__name__}: {str(e)[:80]}"}
        return {"ok": False, "msg": "unhandled"}

    async def _build(self, state, fk: str, key: str) -> dict:
        t = T.find_type(self.sm, T.BUILDINGS[fk][key])
        if t is None:
            return {"ok": False, "msg": f"type {key} not found"}
        # Only PLACE THE ORDER here. Waiting for construction + placement would
        # block the RL step for tens of seconds; placement is handled out of
        # band by place_pending() on every step instead.
        if self.fast_cmd and self.fs is not None:
            seq = self.fs.enqueue_produce(
                t.pointer_self, t.array_index, t.type)
            if seq:
                return {"ok": True, "msg": f"queued {key} shm seq={seq}"}
        if self.fast_cmd:
            return self._send(self.M.M.start_production(t), f"queued {key}")
        res = await asyncio.wait_for(self.M.M.start_production(t), timeout=10)
        code = getattr(res, "result_code", None)
        return {"ok": code == 0, "msg": f"queued {key} code={code}"}

    def _place_type_name(self, type_ptr: int) -> str:
        """Lowercased type name of a pending structure, for placement policy."""
        if not self._place_type_names:
            try:
                for t in self.sm.query_type_class(p=".+"):
                    self._place_type_names[int(t.pointer_self)] = \
                        str(t.name).lower()
            except Exception:                          # noqa: BLE001
                pass
        return self._place_type_names.get(int(type_ptr), "")

    async def place_pending(self, state) -> int:
        """Place any finished buildings around the construction yard.

        Returns the number of buildings placed. Called once per env step.
        Uses one batched PlaceQuery (get_place_locations) instead of probing
        individual cells, which used to cost tens of seconds per step.
        """
        me = T.my_house(state)
        cy = T.my_conyard(state, self.sm)
        debug = os.environ.get("RA2_PLACE_DEBUG") == "1"
        notes: list[str] = []
        if me is None or cy is None:
            if debug:
                print("PLACE_DBG me=%s conyard=%s"
                      % (me is not None, cy is not None), flush=True)
            return 0
        import numpy as np
        from pyra2yr.util import array2coord
        base = np.array([cy.coordinates.x, cy.coordinates.y, 0], dtype=float)
        placed = 0
        limbo_seen: set[int] = set()
        # IMPORTANT: placing a building is simulated as "click the ground".
        # If units are selected, the game interprets that click as a move
        # order - which is exactly the user's bug report ("AI 在操作部队移动
        # 的时候无法放置建筑"). Clear the selection first.
        try:
            await asyncio.wait_for(
                self.M.M.select(objects=[]), timeout=4)
        except Exception:
            pass
        # Resolve the pending structures from the live object table, never from a
        # factory row's cached object.  teacher_build2 (2026-10-22) pressed
        # `fac.object.get()` on both instances for 850 straight decisions and got
        # `spots=0` at radius 15, 23 *and* 31 on env126 plus a bare RuntimeError on
        # env127 -- the two answers a retired handle gives -- while the report
        # counted no in-limbo structure at all: the row still named the object the
        # engine had already delivered.  buildprobe10 landed buildings on this same
        # instance by taking the handle out of the state objects instead, and its
        # helper (env/_build_native_probe.py:86) is what this now mirrors.
        live = [o for o in state.objects
                if int(o.in_limbo) and not int(o.on_map) and T.is_building(o)]
        # Scan unfiltered, skip provably-other-house.  A `pointer_house == me.self`
        # *admission* test is what voided teacher_build3: it logged `own=0/all=1`
        # for 85 straight decisions -- one real pending structure, never pressed --
        # and because ra2_env.py:745 calls this same function, the opening timed out
        # too (`DAGGER_OPENING_TIMEOUT steps=126`).  The field is not a reliable
        # house id for a structure that is finished but not yet on the map, and the
        # same log also showed `own=1/all=2`, so it can only exclude, never select.
        # Excluding keeps the computer's own pending buildings out of our clicks
        # without ever hiding one of ours.
        other_houses = {int(h.self) for h in state.houses if h is not me}
        if debug:
            notes.append("own=%d/all=%d:houses=%s" % (
                sum(1 for o in live if int(o.pointer_house) not in other_houses),
                len(live),
                ",".join(str(int(o.pointer_house)) for o in live)[:48]))
        for obj in live:
            try:
                if int(obj.pointer_house) in other_houses:
                    continue
                # ``Object`` carries no name field, so the label keys the structure
                # by its own pointer plus its type pointer -- the type pointer is
                # what build2 logged (`t=0xd862f08`) and it was not enough to tell
                # a real wait from a retired handle, so the object pointer is here
                # now that the two can disagree.
                label = "o=0x%x:t=0x%x:m=%d" % (
                    int(obj.pointer_self), int(obj.pointer_technotypeclass),
                    int(obj.current_mission))
                # Tracked as soon as the pending structure is identified, before
                # any query or press can fail: a blacklisted object must keep its
                # cursor, and only an object that stops being in limbo may lose it.
                limbo_seen.add(int(obj.pointer_self))
            except Exception:
                continue
            # One query, one answer.  Walking 15 -> 23 -> 31 (build2) put up to
            # three 8 s awaits behind a single caller timeout, which is how
            # `DAGGER_PLACE_ERR step=804 TimeoutError` appeared every twelfth
            # decision, and it bought nothing: an empty 15x15 came back empty at
            # 31x31 too.  31x31 = 961 cells still fits
            # cfg::PLACE_QUERY_MAX_LENGTH = 1024 (constants.hpp:32), above which
            # the DLL silently truncates.
            try:
                spots = await asyncio.wait_for(
                    self.M.get_place_locations(base, obj, 31, 31), timeout=8)
            except Exception as exc:                   # noqa: BLE001
                if debug:
                    notes.append(label + ":query_%s:%s"
                                 % (type(exc).__name__, str(exc)[:50]))
                continue
            if spots is None or len(spots) == 0:
                if debug:
                    notes.append(label + ":spots=0")
                continue
            # Only count real placement attempts. The old code burned all
            # three retries while the location query was transiently empty,
            # leaving a finished building stuck in limbo forever.
            tries = self._place_attempts.get(obj.pointer_self, 0)
            if tries >= 48:
                if debug:
                    notes.append(label + ":tries=%d" % tries)
                continue
            # `tries` is a *cursor*, not just a counter: the query hands back
            # the same list every step, so re-pressing one cell repeats its
            # refusal.  spend2 (2026-10-22) measured exactly that on all four
            # instances -- `limbo=1 done=0:code=1:spots=31` twice and then
            # nothing, with the yard's queue dead for the rest of the match.
            # The cursor used to be cleared the moment a press came back
            # `result_code == 0`, which pinned every episode to the same three
            # farthest cells: buildprobe10 got five consecutive accepts and the
            # structure only appeared on the map after the fifth, so an accept
            # is not a landing and must not reset the rotation.
            d = np.sum((spots - base) ** 2, axis=1)
            # Farthest-first spreads an expanding base.  A static defense is
            # the exception: it must cover the approach, so it goes onto a ring
            # around the yard -- see `_defense_spot_order`.
            name = self._place_type_name(int(obj.pointer_technotypeclass))
            defensive = any(needle in name for needle in DEFENSE_NEEDLES)
            if "prism" in name and PRISM_GEO:
                # Chain the tower into the standing ring instead of parking it
                # next to the yard: rulesmd `[PrismSupport]` pays +150% per
                # neighbour within 8 cells, and a naked tower is not worth the
                # 1500 credits.
                mode = "chain"
                prisms = []
                for other in state.objects:
                    try:
                        if not int(other.on_map) or int(other.in_limbo):
                            continue
                        if "prism" not in self._place_type_name(
                                int(other.pointer_technotypeclass)):
                            continue
                        prisms.append((other.coordinates.x / 256.0,
                                       other.coordinates.y / 256.0))
                    except Exception:                  # noqa: BLE001
                        continue
                order = _prism_spot_order(spots / 256.0, prisms)
            elif defensive:
                # The standing defenses are the arcs already covered; the ring
                # helper picks the cell that leaves the largest gap.
                mode = "ring"
                ring = []
                for other in state.objects:
                    try:
                        if not int(other.on_map) or int(other.in_limbo):
                            continue
                        if not any(needle in self._place_type_name(
                                int(other.pointer_technotypeclass))
                                for needle in DEFENSE_NEEDLES):
                            continue
                        ring.append((other.coordinates.x / 256.0,
                                     other.coordinates.y / 256.0))
                    except Exception:                  # noqa: BLE001
                        continue
                order = _defense_spot_order(spots, base, ring)
            elif any(needle in name for needle in SUPPORT_NEEDLES):
                # A depot on the frontier is a depot the enemy shells first,
                # and the lab behind it is the next loss; keep both inside the
                # defense ring and apart from each other.
                mode = "support"
                support = []
                for other in state.objects:
                    try:
                        if not int(other.on_map) or int(other.in_limbo):
                            continue
                        if not any(needle in self._place_type_name(
                                int(other.pointer_technotypeclass))
                                for needle in SUPPORT_NEEDLES):
                            continue
                        support.append((other.coordinates.x / 256.0,
                                        other.coordinates.y / 256.0))
                    except Exception:                  # noqa: BLE001
                        continue
                order = _support_spot_order(spots, base, support)
            else:
                mode = "far"
                order = np.argsort(-d)
            presses = 0
            for idx in (order[tries % len(order)],
                        order[(tries + 1) % len(order)],
                        order[(tries + 2) % len(order)]):
                if debug:
                    notes.append("%s:%s=%d,%d" % (
                        label, mode,
                        int(spots[int(idx)][0]), int(spots[int(idx)][1])))
                presses += 1
                try:
                    r = await asyncio.wait_for(
                        self.M.M.place_building(
                            building=obj, coordinates=array2coord(spots[int(idx)])),
                        timeout=5)
                except Exception as exc:                   # noqa: BLE001
                    if debug:
                        notes.append(label + ":place_%s" % type(exc).__name__)
                    break
                if getattr(r, "result_code", 1) == 0:
                    placed += 1
                    break
                if debug:
                    # ``result_code`` is the two-valued ResponseCode enum, so 1
                    # only means ERROR; the engine writes the reason here and it
                    # is the difference between "cell blocked" and "this object
                    # is not placeable".
                    notes.append(label + ":code=%s:idx=%d:spots=%d:err=%s"
                                 % (getattr(r, "result_code", None),
                                    int(idx), len(spots),
                                    str(getattr(r, "error_message", ""))[:60]))
            self._place_attempts[obj.pointer_self] = tries + presses
            limbo_seen.add(int(obj.pointer_self))
        # A finished structure that has been delivered onto the map stops
        # appearing in limbo, and only that stops the rotation: the counter is
        # per pending object, so it has to die with the pending object.
        for ptr in list(self._place_attempts):
            if ptr not in limbo_seen:
                self._place_attempts.pop(ptr, None)
        if debug and (placed or notes):
            print("PLACE_DBG placed=%d %s" % (placed, " ".join(notes)),
                  flush=True)
        return placed

    async def _train(self, state, fk: str, key: str) -> dict:
        if key == "special":
            me = T.my_house(state)
            pattern = T.special_unit_pattern(me.faction) if me else ""
            if not pattern:
                return {"ok": False, "msg": "no country special unit"}
        else:
            pattern = T.UNIT_PATTERNS[fk][key]
        t = T.find_type(self.sm, pattern)
        if t is None:
            return {"ok": False, "msg": f"unit {key} not found"}
        if self.fast_cmd and self.fs is not None:
            seq = self.fs.enqueue_produce(
                t.pointer_self, t.array_index, t.type)
            if seq:
                return {"ok": True, "msg": f"train {key} shm seq={seq}"}
        if self.fast_cmd:
            return self._send(self.M.M.start_production(t), f"train {key}")
        res = await asyncio.wait_for(self.M.M.start_production(t), timeout=10)
        code = getattr(res, "result_code", None)
        return {"ok": code == 0, "msg": f"train {key} code={code}"}

    async def _attack(self, state, units) -> dict:
        enemies = T.enemy_objects(state)
        if not units or not enemies:
            return {"ok": False, "msg": "nothing to attack"}
        anchor = units[0]
        target = min(enemies, key=lambda e: (e.coordinates.x - anchor.coordinates.x) ** 2
                     + (e.coordinates.y - anchor.coordinates.y) ** 2)
        fast = self._fast_unit_order(
            12, units,
            x=target.coordinates.x, y=target.coordinates.y,
            z=getattr(target.coordinates, "z", 0),
            what=f"{len(units)} units -> attack")
        if fast is not None:
            return fast
        coro = self.M.M.attack_move(objects=units,
                                    coordinates=target.coordinates)
        if self.fast_cmd:
            return self._send(coro, f"{len(units)} units -> attack")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": f"{len(units)} units -> attack"}

    async def _defend(self, state, units) -> dict:
        cy = T.my_conyard(state, self.sm)
        if not units or cy is None:
            return {"ok": False, "msg": "nothing to defend"}
        fast = self._fast_unit_order(
            12, units, x=cy.coordinates.x, y=cy.coordinates.y,
            z=getattr(cy.coordinates, "z", 0),
            what=f"{len(units)} units -> defend base")
        if fast is not None:
            return fast
        coro = self.M.M.attack_move(objects=units,
                                    coordinates=cy.coordinates)
        if self.fast_cmd:
            return self._send(coro, f"{len(units)} units -> defend base")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": f"{len(units)} units -> defend base"}

    async def _scout(self, state, units) -> dict:
        if not units:
            return {"ok": False, "msg": "no units"}
        u = units[0]
        tx = u.coordinates.x + 6000 if u.coordinates.x < 12000 else u.coordinates.x - 6000
        ty = u.coordinates.y
        fast = self._fast_unit_order(
            6, [u], x=tx, y=ty, z=getattr(u.coordinates, "z", 0),
            what="scouting")
        if fast is not None:
            return fast
        from ra2yrproto import ra2yr
        coro = self.M.M.move(objects=[u],
                             coordinates=ra2yr.Coordinates(x=tx, y=ty, z=0))
        if self.fast_cmd:
            return self._send(coro, "scouting")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": "scouting"}

    async def _hold(self, units) -> dict:
        if not units:
            return {"ok": False, "msg": "no units"}
        fast = self._fast_unit_order(
            10, units, has_coordinates=False,
            what=f"{len(units)} units hold")
        if fast is not None:
            return fast
        coro = self.M.M.stop(objects=units)
        if self.fast_cmd:
            return self._send(coro, f"{len(units)} units hold")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": f"{len(units)} units hold"}

    async def _repair(self, state, fk: str) -> dict:
        """Send damaged vehicles to a service depot for repair.

        The game repairs automatically once a damaged vehicle is sent to the
        depot, so this is just "move damaged units there" (the same thing a
        human does with the repair cursor).
        """
        me = T.my_house(state)
        if me is None:
            return {"ok": False, "msg": "no player"}
        depot = T.find_type(self.sm, r"Service\s+Depot")
        if depot is None:
            return {"ok": False, "msg": "no service depot tech"}
        bld = next((o for o in state.objects
                    if o.pointer_house == me.self
                    and o.pointer_technotypeclass == depot.pointer_self), None)
        if bld is None:
            return {"ok": False, "msg": "no service depot built"}
        hurt = [o for o in T.my_units(state) if o.health < 250]
        if not hurt:
            return {"ok": False, "msg": "nothing to repair"}
        fast = self._fast_unit_order(
            6, hurt,
            x=bld.coordinates.x, y=bld.coordinates.y,
            z=getattr(bld.coordinates, "z", 0),
            what=f"{len(hurt)} damaged units -> depot")
        if fast is not None:
            return fast
        coro = self.M.M.move(objects=hurt, coordinates=bld.coordinates)
        if self.fast_cmd:
            return self._send(coro, f"{len(hurt)} damaged units -> depot")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": f"{len(hurt)} damaged units -> depot"}

    async def _sell(self, state) -> dict:
        """Sell the least valuable building (typically a spare defense or a
        wall) - gives back cash and frees build space."""
        me = T.my_house(state)
        if me is None:
            return {"ok": False, "msg": "no player"}
        mine = [o for o in T.my_objects(state) if o.health < 900]
        # walls/sandbags first (cheapest), never the con-yard
        walls = [o for o in mine if o.health <= 200]
        target = (walls or mine)[:1]
        if not target:
            return {"ok": False, "msg": "nothing to sell"}
        await asyncio.wait_for(self.M.M.sell(objects=target), timeout=10)
        return {"ok": True, "msg": "sold 1 structure"}

    async def _enter_transport(self, state, units) -> dict:
        """Load infantry into the nearest own transport (IFV etc.) if present."""
        me = T.my_house(state)
        if me is None or not units:
            return {"ok": False, "msg": "nothing to load"}
        # any own vehicle whose name looks like a transport / IFV
        pat = re.compile(r"IFV|Multigunner|Amphibious\s+Transport|Nighthawk",
                         re.I)
        carrier = None
        for o in T.my_objects(state):
            if o.health >= 900:
                continue
            for t in self.sm.query_type_class(p=".+"):
                if t.pointer_self == o.pointer_technotypeclass and pat.search(t.name):
                    carrier = o
                    break
            if carrier is not None:
                break
        if carrier is None:
            return {"ok": False, "msg": "no transport"}
        fast = self._fast_unit_order(
            6, units,
            x=carrier.coordinates.x, y=carrier.coordinates.y,
            z=getattr(carrier.coordinates, "z", 0),
            what=f"{len(units)} units -> transport")
        if fast is not None:
            return fast
        coro = self.M.M.move(objects=units,
                             coordinates=carrier.coordinates)
        if self.fast_cmd:
            return self._send(coro, f"{len(units)} units -> transport")
        await asyncio.wait_for(coro, timeout=10)
        return {"ok": True, "msg": f"{len(units)} units -> transport"}


