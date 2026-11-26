"""Type lookup helpers + faction-aware building/unit name tables.

The game exposes every TypeClass through `state.query_type_class(p=".+")`.
We resolve by name pattern (regex) because the numeric `prerequisites` indexes
are unreliable under Ares/Phobos (verified: an allied power plant reported a
infantry name as its prerequisite).
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ra2yrproto import ra2yr as _proto

# Only these four type kinds may go through ProduceOrder/start_production:
# the engine validates with HouseClass::CanBuild, which is only valid for
# TechnoTypes. Walls/fences/terrain/smudges are separate (much smaller)
# objects; reading their fields goes out of bounds and crashed the game at
# 0x4F78C8 (2026-10-16, "Allied Wall" fed to CanBuild).
TECHNO_TYPE_KINDS = frozenset((
    _proto.ABSTRACT_TYPE_BUILDINGTYPE,
    _proto.ABSTRACT_TYPE_UNITTYPE,
    _proto.ABSTRACT_TYPE_INFANTRYTYPE,
    _proto.ABSTRACT_TYPE_AIRCRAFTTYPE,
))

# faction -> Chinese side name used by the game's HouseClass.faction
FACTION_ALLY = "Alliance"
FACTION_SOVIET = "Arabs"
FACTION_YURI = "Yuri"

# Per-faction buildable patterns, ordered by the standard opening.
BUILD_ORDER_PATTERNS = ["power", "refinery", "barracks", "war_factory", "radar", "lab"]

BUILDINGS = {
    FACTION_ALLY: {
        "power":       r"Allied\s+Power\s+Plant",
        "refinery":    r"Allied\s+Ore\s+Refinery",
        "barracks":    r"Allied\s+Barracks",
        "war_factory": r"Allied\s+War\s+Factory",
        "radar":       r"Airforce\s+Command",
        "lab":         r"Battle\s+Lab",
    },
    FACTION_SOVIET: {
        "power":       r"Soviet\s+Tesla\s+Reactor",
        "refinery":    r"Soviet\s+Ore\s+Refinery",
        "barracks":    r"Soviet\s+Barracks",
        "war_factory": r"Soviet\s+War\s+Factory",
        "radar":       r"Soviet\s+Radar\s+Tower",
        "lab":         r"Soviet\s+Battle\s+Lab",
    },
    FACTION_YURI: {
        "power":       r"Yuri\s+Bio\s+Reactor",
        "refinery":    r"Yuri\s+Ore\s+Refinery",
        "barracks":    r"Yuri\s+Barracks",
        "war_factory": r"Yuri\s+War\s+Factory",
        "radar":       r"Psychic\s+Sensor",
        "lab":         r"Yuri\s+Battle\s+Lab",
    },
}

UNIT_PATTERNS = {
    FACTION_ALLY: {
        "infantry": r"^(?:G\.?I\.?|Guardian\s+GI)$",
        "vehicle":  r"^Grizzly(?:\s+Battle\s+Tank)?$",
        "miner":    r"^Chrono\s+Miner$",
    },
    FACTION_SOVIET: {
        "infantry": r"^Conscript$",
        "vehicle":  r"^Rhino(?:\s+Heavy\s+Tank|\s+Tank)?$",
        "miner":    r"^War\s+Miner$",
    },
    FACTION_YURI: {
        "infantry": r"^Initiate$",
        "vehicle":  r"^Lasher(?:\s+Tank)?$",
        "miner":    r"^Slave\s+Miner$",
    },
}

CONYARD_PATTERN = r"Construction\s+Yard"

# ---------------------------------------------------------------------------
# Countries (ModEnc: rules(md).ini [Countries] - order is hardcoded by the
# engine and must not be reordered). The internal names are what
# HouseClass.faction reports at runtime.
# ---------------------------------------------------------------------------
COUNTRIES = {
    0: "Americans",       # USA        - Paratroopers
    1: "Alliance",        # Korea      - Black Eagle
    2: "French",          # France     - Grand Cannon
    3: "Germans",         # Germany    - Tank Destroyer
    4: "British",         # Britain    - Sniper
    5: "Africans",        # Libya      - Demolition Truck
    6: "Arabs",           # Iraq       - Desolator
    7: "Confederation",   # Cuba       - Terrorist
    8: "Russians",        # Russia     - Tesla Tank
    9: "YuriCountry",     # Yuri       - Yuri Prime
}

# Country-exclusive units ("特殊兵种"). These are the units the agent can only
# build when playing that country; they are what makes a faction feel distinct.
COUNTRY_UNITS = {
    "Americans":     r"Paratrooper|American\s+Paratrooper",
    "Alliance":      r"Black\s+Eagle",
    "French":        r"Grand\s+Cannon",
    "Germans":       r"Tank\s+Destroyer",
    "British":       r"Sniper",
    "Africans":      r"Demolition\s+Truck",
    "Arabs":         r"Desolator",
    "Confederation": r"Terrorist",
    "Russians":      r"Tesla\s+Tank",
    "YuriCountry":   r"Yuri\s+Prime|Yuri\s+X",
}


def country_of(faction: str) -> str:
    """Map HouseClass.faction to the country key used above."""
    return faction if faction in COUNTRY_UNITS else "Alliance"


def special_unit_pattern(faction: str) -> str:
    return COUNTRY_UNITS.get(country_of(faction), "")


def faction_key(faction: str) -> str:
    if faction == FACTION_SOVIET:
        return FACTION_SOVIET
    if faction == FACTION_YURI:
        return FACTION_YURI
    return FACTION_ALLY


def find_type(state: Any, pattern: str,
              faction_prefix: str | None = None) -> Optional[Any]:
    """First *techno* TypeClass whose name matches the regex (case-insensitive).

    `faction_prefix` (e.g. "Allied") is IMPORTANT: type names for the three
    factions differ only by prefix ("Allied War Factory" vs "Soviet War
    Factory"), and a pattern like "War Factory" happily matches all of them.
    Without the filter the agent kept ordering *Soviet* units while playing
    allied -> the game answered "unbuildable" forever.

    Only BuildingType/UnitType/InfantryType/AircraftType classes are returned.
    Everything else (walls, fences, terrain, ...) must never reach
    ProduceOrder - see TECHNO_TYPE_KINDS above.
    """
    rx = re.compile(pattern, re.I)
    # Auto-detect the player's faction when the caller did not specify one:
    # state is a pyra2yr StateManager, so state.s is the current GameState.
    cache = getattr(state, "_find_type_cache", None)
    if cache is None:
        try:
            cache = {}
            state._find_type_cache = cache
        except Exception:
            cache = None
    # Type pointers are only valid inside the game process that produced them.
    # The StateManager survives match restarts (episode end -> gm.stop_game()
    # -> env.reset()), so when the frame counter jumps backwards (= new match
    # / new process) the cached entries are stale: an old "Allied Power Plant"
    # pointer once landed on a wall object in the new process and CanBuild
    # crashed (0x4F78C8). Drop the cache on every generation change.
    if cache is not None:
        try:
            s0 = getattr(state, "s", None)
            frm = int(s0.current_frame) if s0 is not None else 0
        except Exception:
            frm = 0
        prev = cache.get("_frame")
        if prev is None or (frm > 0 and frm < prev):
            cache.clear()
        if frm > 0:
            cache["_frame"] = frm
    if faction_prefix is None:
        try:
            s = getattr(state, "s", None)
            me = next((h for h in s.houses if h.current_player), None) \
                if s is not None else None
            if me is not None:
                faction_prefix = prefix_for(me.faction)
        except Exception:
            pass
    # Memoize per StateManager: the type table is static for a game process,
    # and re-scanning ~2k types per call was 60+ ms of every env step.
    if cache is not None and faction_prefix is not None:
        hit = cache.get((pattern, faction_prefix))
        if hit is not None:
            return hit
    pref = re.compile(f"^{re.escape(faction_prefix)}", re.I) \
        if faction_prefix else None
    result = None
    for t in state.query_type_class(p=".+"):
        if t.type not in TECHNO_TYPE_KINDS:
            continue
        # BuildingType names are faction-prefixed ("Allied Barracks",
        # "Soviet Barracks"), but UnitType/InfantryType names are usually
        # unprefixed ("Grizzly Battle Tank", "G.I."). Applying the prefix to
        # units made every production lookup fail with no-type:infantry /
        # no-type:vehicle while buildings still worked.
        is_building = t.type == _proto.ABSTRACT_TYPE_BUILDINGTYPE
        if pref is not None and is_building and not pref.search(t.name):
            continue
        if rx.search(t.name):
            result = t
            break
    if cache is not None and faction_prefix is not None and result is not None:
        cache[(pattern, faction_prefix)] = result
    return result


FACTION_PREFIX = {
    "Alliance": "Allied",       # Korea (and the allied faction generally)
    "Americans": "Allied",
    "French": "Allied",
    "Germans": "Allied",
    "British": "Allied",
    "Arabs": "Soviet",
    "Africans": "Soviet",
    "Confederation": "Soviet",
    "Russians": "Soviet",
    "YuriCountry": "Yuri",
}


def prefix_for(faction: str) -> str:
    """HouseClass.faction -> the name prefix used by that faction's types."""
    return FACTION_PREFIX.get(faction, "Allied")


def find_all_types(state: Any, pattern: str) -> list:
    rx = re.compile(pattern, re.I)
    return [t for t in state.query_type_class(p=".+")
            if t.type in TECHNO_TYPE_KINDS and rx.search(t.name)]


def my_house(state: Any):
    return next((h for h in state.houses if h.current_player), None)


def my_objects(state: Any) -> list:
    me = my_house(state)
    if me is None:
        return []
    return [o for o in state.objects if o.on_map and o.pointer_house == me.self]


def is_building(o: Any) -> bool:
    """Structures, from the engine's own abstract type.

    ``deployed`` is a deploy pose: only Unit()/Infantry() ever set it, so a
    structure reports it false and a GI in his sandbagger reports it true.
    Anything that used ``deployed`` to mean "is a building" counted the wrong
    objects in both directions.
    """
    return o.object_type == _proto.ABSTRACT_TYPE_BUILDING


def my_units(state: Any) -> list:
    """Field objects: own non-structures, minus vehicles sieged into place."""
    return [o for o in my_objects(state)
            if not is_building(o)
            and not (o.deployed and o.object_type == _proto.ABSTRACT_TYPE_UNIT)]


def my_conyard(state: Any, sm: Any = None):
    """The construction yard.

    MUST be resolved by TypeClass pointer. The obvious fallback ("high HP and
    stationary") also matches a *packed MCV* (hp=1000, destination=0), which
    made the opening script believe the base was already deployed and sent it
    straight to "build power plant" - a request the game rejects with code=1
    forever. So: type match or nothing.
    """
    me = my_house(state)
    if me is None:
        return None
    if sm is None:
        return None
    t = find_type(sm, CONYARD_PATTERN)
    if t is None:
        return None
    return next((o for o in state.objects
                 if o.pointer_house == me.self
                 and o.pointer_technotypeclass == t.pointer_self), None)


def my_mcv(state: Any):
    """A packed MCV: high HP, not deployed, still mobile."""
    return next((o for o in my_objects(state)
                 if o.health >= 900 and not o.deployed), None)


def enemy_objects(state: Any) -> list:
    me = my_house(state)
    if me is None:
        return []
    real = {h.self for h in state.houses
            if h.name not in ("Neutral", "Special") and not h.defeated}
    return [o for o in state.objects
            if o.on_map and o.pointer_house in real and o.pointer_house != me.self]
