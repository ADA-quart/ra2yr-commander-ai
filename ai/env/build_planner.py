"""Dependency-aware build ordering.

Instead of hardcoding "power, refinery, barracks, wall, ..." this module reads
the real prerequisite graph out of the live game and topologically sorts it:

    plan_for(state, sm, ["Battle Lab", "Patriot Missile"])
    -> ["Allied Power Plant", "Allied Ore Refinery", "Allied Barracks",
        "Allied War Factory", "Allied Battle Lab", "Allied Patriot Missile"]

Why this matters (docs/game-rules.md 3.1):
  * the war factory needs BOTH barracks and construction yard
  * radar needs the ore refinery
  * walls need the barracks
  * the battle lab needs the war factory
...so a hand-written sequence silently becomes wrong whenever the target set
changes (different faction, different map, different strategy).
"""
from __future__ import annotations

from typing import Any, Iterable

from ra2yrproto import ra2yr


def _building_slots(sm: Any) -> dict[int, tuple[str, list[int], int, int]]:
    """array_index -> (name, prerequisites, tech_level, cost) for buildings."""
    out: dict[int, tuple[str, list[int], int, int]] = {}
    for t in sm.query_type_class(p=".+"):
        if t.type != ra2yr.ABSTRACT_TYPE_BUILDINGTYPE:
            continue
        out[t.array_index] = (t.name, list(t.prerequisites), t.tech_level, t.cost)
    return out


def _resolve(slots, name: str):
    for idx, (n, pre, tech, cost) in slots.items():
        if n == name:
            return idx, n, pre, tech, cost
    return None


def find_building(slots, pattern: str):
    import re
    rx = re.compile(pattern, re.I)
    for idx in sorted(slots):
        n = slots[idx][0]
        if rx.search(n):
            return idx, n
    return None


def plan_for(sm: Any, targets: Iterable[str],
             owned: Iterable[str] = (),
             faction_prefix: str | None = None) -> list[str]:
    """Topologically sorted build order that yields `targets`.

    `targets` / `owned` are building-name regex patterns.
    `faction_prefix` (e.g. "Allied") restricts the graph to one faction -
    without it "Battle Lab" would resolve to the allied, soviet AND yuri labs
    because their names all contain that phrase.
    Returns the list of building names to construct, in order.
    """
    import re
    slots = _building_slots(sm)
    if faction_prefix:
        pref = re.compile(f"^{re.escape(faction_prefix)}", re.I)
        slots = {i: v for i, v in slots.items() if pref.search(v[0])}
    owned_rx = [re.compile(p, re.I) for p in owned]
    target_rx = [re.compile(p, re.I) for p in targets]

    needed: list[str] = []          # names we must end up with
    visited: set[str] = set()

    def already(name: str) -> bool:
        return any(rx.search(name) for rx in owned_rx)

    def visit(idx: int) -> None:
        if idx not in slots:
            return
        name, pre, _tech, _cost = slots[idx]
        if name in visited or already(name):
            return
        visited.add(name)
        for p in pre:
            if p >= 0:
                visit(p)
        needed.append(name)

    for pattern in target_rx:
        for idx in sorted(slots):
            if pattern.search(slots[idx][0]):
                visit(idx)
    return needed


def next_step(sm: Any, targets: Iterable[str],
              owned: Iterable[str] = (),
              faction_prefix: str | None = None) -> str | None:
    """The very next building to construct (first missing item in the plan)."""
    import re
    plan = plan_for(sm, targets, owned, faction_prefix)
    owned_rx = [re.compile(p, re.I) for p in owned]
    for name in plan:
        if not any(rx.search(name) for rx in owned_rx):
            return name
    return None
