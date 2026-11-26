"""Offline check: the siege army shoots a base from outside its ring.

r61 (2026-10-26) sent 20 Grizzlies (range 5.0) at the yard and lost 17 of them
in fifty decisions while the yard stayed on 1000 HP: the army walked into a
Tesla Coil (7.0) / Prism Cannon (8.0) ring it could not answer.  Two rules fix
that -- buy the Prism Tank (range 10.0) up to six, and once enough of the group
out-ranges the ring press a cell on the ``range - 1.5`` circle instead of the
structure.

This checks the geometry and the purchase without a game:

  * 8 Prism Tanks + 4 Grizzlies -> a passable cell 8.5..9.25 cells from the
    yard (outside a Tesla Coil's 7.0 and a Prism Cannon's 8.0), never the
    yard's own cell.
  * 5 Prism Tanks + 10 Grizzlies -> a cell: 33% of the *front* group clears
    the 0.25 share.  r62 refused this exact shape with 0.4.
  * 2 Prism Tanks + 16 Grizzlies -> None: the three-tank floor is what makes
    the ring answerable.
  * 3 Prism Tanks at the wall + 20 Grizzlies 60 cells behind -> a cell: the
    marching tail must not dilute the share (r62 env2's 5/25 whole-map ratio).
  * `_stage_cell` returns a cell on the 16-cell gathering ring while the
    column is still strung out (r62 pressed at dmed 23..74 and the yard never
    lost a hit point).
  * `_siege_tank_item` returns the legal Prism Tank entry while fewer than six
    stand, and None once six do (or the mask forbids it).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ["HSJJ_SIEGE"] = "1"

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import QueueKind  # noqa: E402
from env.commander_teacher import (SIEGE_TANK_TARGET,  # noqa: E402
                                   _siege_tank_item, _stage_cell,
                                   _standoff_cell)
from env.native_commander_adapter import (OBJECT_IN_LIMBO,  # noqa: E402
                                          OBJECT_IS_BUILDING)

SIDE = 238
PRISM = 0x5001
GRIZZLY = 0x5002
YARD = 0x5003
YARD_CELL = (100, 100)


class Stub:
    """The slice of the adapter the two helpers read."""

    def __init__(self) -> None:
        self._objects = np.zeros((40, 10), dtype=np.int64)
        self.items: dict[int, SimpleNamespace] = {
            7: SimpleNamespace(pointer_self=PRISM, name="Prism Tank",
                               kind=QueueKind.VEHICLE),
            8: SimpleNamespace(pointer_self=GRIZZLY,
                               name="Grizzly Battle Tank",
                               kind=QueueKind.VEHICLE),
            9: SimpleNamespace(pointer_self=YARD,
                               name="Allied Construction Yard",
                               kind=QueueKind.BUILDING),
        }
        self.mask = {"item_id": np.zeros(64, dtype=np.int8)}
        self.mobile_slots: list[int] = []
        self._passable = np.ones((SIDE, SIDE), dtype=bool)
        self._map_width = SIDE
        self._map_height = SIDE
        self._base_cell = (60, 100)

    def _object_cell(self, slot: int) -> tuple[int, int]:
        return (int(self._objects[slot, 3]) // 256,
                int(self._objects[slot, 4]) // 256)

    def _cell_valid(self, cell: tuple[int, int]) -> bool:
        x, y = int(cell[0]), int(cell[1])
        if x < 0 or y < 0 or x >= self._map_width or y >= self._map_height:
            return False
        return bool(self._passable[y, x])

    def _blocked_building_cells(self) -> set[tuple[int, int]]:
        cells: set[tuple[int, int]] = set()
        for row in self._objects:
            if not int(row[6]) & OBJECT_IS_BUILDING:
                continue
            if int(row[6]) & OBJECT_IN_LIMBO:
                continue
            x, y = int(row[3]) // 256, int(row[4]) // 256
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    cells.add((x + dx, y + dy))
        return cells

    def unit(self, slot: int, type_ptr: int, cell: tuple[int, int]) -> int:
        self._objects[slot, 0] = 0x9000 + slot
        self._objects[slot, 1] = type_ptr
        self._objects[slot, 3] = cell[0] * 256
        self._objects[slot, 4] = cell[1] * 256
        self._objects[slot, 6] = 1
        self.mobile_slots.append(slot)
        return slot

    def building(self, slot: int, type_ptr: int, cell: tuple[int, int]) -> int:
        self._objects[slot, 0] = 0x9100 + slot
        self._objects[slot, 1] = type_ptr
        self._objects[slot, 3] = cell[0] * 256
        self._objects[slot, 4] = cell[1] * 256
        self._objects[slot, 6] = 1 | OBJECT_IS_BUILDING
        return slot


def column(stub: Stub, prism: int, grizzly: int) -> list[int]:
    """A column at the wall -- every unit inside the 24-cell front band."""
    slots = []
    slot = 0
    for _ in range(prism):
        slots.append(stub.unit(slot, PRISM, (84, 90 + slot)))
        slot += 1
    for _ in range(grizzly):
        slots.append(stub.unit(slot, GRIZZLY, (84, 90 + slot)))
        slot += 1
    return slots


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5)


def main() -> int:
    assert SIEGE_TANK_TARGET == 6, SIEGE_TANK_TARGET

    # Eight Prism Tanks own the ring; four Grizzlies do not answer it.
    stub = Stub()
    yard = stub.building(30, YARD, YARD_CELL)
    slots = column(stub, prism=8, grizzly=4)
    cell = _standoff_cell(stub, yard, slots)
    assert cell is not None, "standoff refused an eight-tank group"
    dist = distance(cell, YARD_CELL)
    assert 8.5 <= dist <= 9.25, (cell, dist)
    assert cell != YARD_CELL, cell
    assert stub._cell_valid(cell), cell
    assert cell not in stub._blocked_building_cells(), cell
    assert dist > 7.0, "inside a Tesla Coil's reach: %s" % dist
    print("standoff 8 prism + 4 grizzly -> %s, %.2f cells from the yard"
          % (cell, dist))

    # A third of the front group is enough: r62 env2's 5 Prism Tanks out of 15
    # near units were refused by the old 0.4 share while the base ring killed
    # the rest.
    third = Stub()
    third_yard = third.building(30, YARD, YARD_CELL)
    third_slots = column(third, prism=5, grizzly=10)
    assert _standoff_cell(third, third_yard, third_slots) is not None

    # Two long-range units cannot answer a ring; the three-tank floor holds.
    thin = Stub()
    thin_yard = thin.building(30, YARD, YARD_CELL)
    thin_slots = column(thin, prism=2, grizzly=16)
    assert _standoff_cell(thin, thin_yard, thin_slots) is None

    # A pure short-range army would just park out of its own reach.
    short = Stub()
    short_yard = short.building(30, YARD, YARD_CELL)
    short_slots = column(short, prism=0, grizzly=12)
    assert _standoff_cell(short, short_yard, short_slots) is None

    # The marching tail must not dilute the share: three tanks at the wall with
    # twenty Grizzlies sixty cells behind is exactly r62 env2's 5/25.
    tail = Stub()
    tail_yard = tail.building(30, YARD, YARD_CELL)
    near_slots = [tail.unit(s, PRISM, (92, 96 + s)) for s in range(3)]
    for s in range(20):
        tail.unit(3 + s, GRIZZLY, (40, 20 + s))
    cell = _standoff_cell(tail, tail_yard, near_slots + list(range(3, 23)))
    assert cell is not None and 8.5 <= distance(cell, YARD_CELL) <= 9.25, cell
    print("standoff 5/15 -> cell, 2/18 and 0/12 refused, 3-near/20-far -> cell")

    # Staging: a strung-out column gathers on the 16-cell ring.
    stage = Stub()
    stage_yard = stage.building(30, YARD, YARD_CELL)
    stage_slots = [stage.unit(s, GRIZZLY, (100, 100 + 30 + s))
                   for s in range(10)]
    cell = _stage_cell(stage, stage_yard, stage_slots)
    assert cell is not None, "no staging cell"
    sdist = distance(cell, YARD_CELL)
    assert 15.25 <= sdist <= 16.75, (cell, sdist)
    assert stage._cell_valid(cell), cell
    assert cell not in stage._blocked_building_cells(), cell
    print("stage -> %s, %.2f cells from the yard" % (cell, sdist))

    # Purchase: the legal Prism Tank entry while the group is short of six.
    buy = Stub()
    buy.mask["item_id"][7] = 1
    buy.mask["item_id"][8] = 1
    buy_slots = column(buy, prism=2, grizzly=4)
    assert _siege_tank_item(buy) == 7, _siege_tank_item(buy)

    # Six fielded: the rule stops asking.
    full = Stub()
    full.mask["item_id"][7] = 1
    column(full, prism=6, grizzly=4)
    assert _siege_tank_item(full) is None

    # The mask is the only legality check; without it nothing is pressed.
    blocked = Stub()
    column(blocked, prism=2, grizzly=4)
    assert _siege_tank_item(blocked) is None
    print("purchase -> 7 (2 fielded), None (6 fielded), None (mask closed)")
    assert buy_slots
    print("SIEGE_STANDOFF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
