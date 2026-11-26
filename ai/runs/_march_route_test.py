"""Offline check: a press must follow the route round a lake, not the shore.

r53 pressed the enemy yard 17 times and its HP stayed 1000 because the old
march search was capped at 24 cells and arctic_circle's bases sit on opposite
shores.  r56 fixed that but the field still walked *through our own structures*:
the guided search, which may not step on an occupied cell, found only a
5-step improvement inside 24 steps, so the army walked six cells and stopped.

This builds the same shape -- lake band between the two bases with a single
bridge, plus our own building on the first route step -- and asserts the field
avoids the footprint and every press keeps moving the army closer.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import (  # noqa: E402
    CommandMode, CommanderAction)
from env.native_commander_adapter import (  # noqa: E402
    CONTACT_CELLS, NativeCommanderAdapter, OBJECT_IS_BUILDING)

SIDE = 238
START = (120, 215)
TARGET = (31, 164)
BRIDGE_X = 100


class Stub(NativeCommanderAdapter):
    pass


def make_stub(passable: np.ndarray) -> Stub:
    stub = Stub.__new__(Stub)
    stub._passable = passable
    stub._map_width = SIDE
    stub._map_height = SIDE
    stub.map_seq = 1
    stub.require_known_cells = False
    stub._known_cells = None
    stub._blocked_gen = -1
    stub.generation = 1
    stub._blocked_cells = set()
    stub._objects = np.zeros((40, 10), dtype=np.int64)
    stub._objects[0, 3] = START[0] * 256
    stub._objects[0, 4] = START[1] * 256
    return stub


def lake_grid() -> np.ndarray:
    grid = np.ones((SIDE, SIDE), dtype=bool)
    # Water band with one two-cell bridge, between the two bases
    # (START y=208 south of the band, TARGET y=164 north of it).
    grid[175:205, :] = False
    grid[175:205, BRIDGE_X:BRIDGE_X + 2] = True
    return grid


def place_unit(stub: Stub, cell: tuple[int, int]) -> None:
    stub._objects[0, 3] = cell[0] * 256
    stub._objects[0, 4] = cell[1] * 256


def add_building(stub: Stub, slot: int, cell: tuple[int, int]) -> None:
    stub._objects[slot, 3] = cell[0] * 256
    stub._objects[slot, 4] = cell[1] * 256
    stub._objects[slot, 6] = OBJECT_IS_BUILDING
    stub._blocked_gen = -1


def route(stub: Stub) -> float | None:
    return stub._path_distance([0], TARGET[0], TARGET[1])


def main() -> int:
    stub = make_stub(lake_grid())
    place_unit(stub, START)
    field = stub._path_field(*TARGET)
    assert field is not None, "no field"
    steps = int(field[START[1], START[0]])
    print("ground steps start->target = %d (euclid %.1f)"
          % (steps, float(np.hypot(START[0] - TARGET[0],
                                   START[1] - TARGET[1]))))
    assert steps > 60, "the synthetic lake did not lengthen the route"

    # Our own base wall stands across the corridor at the bridge.  The route
    # must pay the footprint penalty there (r57's hard wall left the enemy yard
    # with thirty reachable cells and no route at all), and no cell may become
    # unreachable.
    slot = 1
    for wx in range(60, 111, 5):
        add_building(stub, slot, (wx, 207))
        slot += 1
    field2 = stub._path_field(*TARGET)
    assert field2 is not None, "no field after wall"
    wall = field2[205:210, 60:111]
    assert int((wall < 0).sum()) == 0, "wall sealed the corridor"
    steps2 = stub._path_distance([0], TARGET[0], TARGET[1])
    assert steps2 is not None, "no route after wall"
    assert steps2 >= steps + 20, \
        "wall cost only %s steps (was %d)" % (steps2, steps)
    print("wall x=58..112 y=205..209: route %d -> %s, every cell reachable"
          % (steps, steps2))

    # Presses must keep making progress with the obstacle in place.
    pos = START
    presses = 0
    seen = []
    while presses < 30:
        before = route(stub)
        wx, wy, _reach = stub._march_cell(TARGET[0], TARGET[1], [0])
        after = stub._path_field(*TARGET)[wy, wx]
        seen.append((presses, pos, (wx, wy), round(before or -1, 1)))
        if before is not None and before <= 14:
            break
        if (wx, wy) == pos:
            print("STALLED at press %d cell %s" % (presses, pos))
            return 1
        if before is not None and after >= 0 and after > before - 10:
            print("NO_PROGRESS press=%d route=%s waypoint_field=%s"
                  % (presses, before, after))
            return 1
        pos = (wx, wy)
        place_unit(stub, pos)
        presses += 1
    for row in seen[:4] + seen[-3:]:
        print("press=%-2d from=%-12s to=%-12s route=%s" % row)
    print("presses=%d final=%s route=%s" % (presses, pos, route(stub)))
    if route(stub) is None or route(stub) > 14:
        print("NO_REACH")
        return 1

    # A column whose head is already at the wall must name the building, not a
    # march waypoint for the median.  r60 env1 (2026-10-26) pressed
    # `dmin=9 dmed=26 c=40,167 p=71` with 18 units: the waypoint sat 9 cells
    # short of the enemy yard -- outside Grizzly range (5) and inside the base
    # guns -- and the ground route went 71 -> 88 while the army went 18 -> 12.
    flat = make_stub(np.ones((SIDE, SIDE), dtype=bool))
    flat._own_house = 1
    orders: list[dict] = []

    class Ring:
        def enqueue_unit_order(self, kind, ptrs, **kw):
            orders.append(dict(kind=kind, ptrs=list(ptrs), **kw))
            return len(orders)

    flat.fs = Ring()
    yard = (100, 100)
    yard_slot = 30
    for unit_slot in range(12):
        flat._objects[unit_slot, 0] = 1000 + unit_slot
        flat._objects[unit_slot, 2] = 0
    add_building(flat, yard_slot, yard)
    flat._objects[yard_slot, 0] = 777
    flat._objects[yard_slot, 2] = 0

    def column(offsets: list[int]) -> None:
        for unit_slot, dy in enumerate(offsets):
            flat._objects[unit_slot, 3] = yard[0] * 256
            flat._objects[unit_slot, 4] = (yard[1] + dy) * 256
        flat._blocked_gen = -1

    def press() -> tuple[dict, str]:
        orders.clear()
        result = flat._attack(
            list(range(12)),
            CommanderAction(mode=int(CommandMode.ATTACK),
                            target_slot=yard_slot))
        assert result["ok"], result
        assert orders, "no order enqueued"
        return orders[-1], str(result["reason"])

    # Head 9 cells out, median 21: the gate must name the yard itself.
    column([9] + list(range(17, 28)))
    head = flat._nearest_distance(list(range(12)), *yard)
    ground = flat._path_distance(list(range(12)), *yard)
    assert head <= CONTACT_CELLS, head
    assert ground is not None and ground > 14, ground
    order, reason = press()
    assert (order["x"], order["y"]) == (yard[0] * 256 + 128,
                                        yard[1] * 256 + 128), order
    assert "c%d,%d" % yard in reason, reason
    print("contact head=9 median=%d -> names the yard cell (%s)"
          % (round(ground), reason))

    # The same column still 30+ cells out gets a waypoint, not the yard cell:
    # the gate must not turn every press into a click onto an occupied cell.
    column(list(range(30, 42)))
    head = flat._nearest_distance(list(range(12)), *yard)
    ground = flat._path_distance(list(range(12)), *yard)
    assert head > CONTACT_CELLS, head
    assert ground is not None and ground > 14, ground
    order, reason = press()
    assert (order["x"], order["y"]) != (yard[0] * 256 + 128,
                                        yard[1] * 256 + 128), order
    print("far median=%d -> waypoint c%d,%d (%s)"
          % (round(ground), order["x"] // 256, order["y"] // 256, reason))
    print("CONTACT_OK")
    print("ROUTE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
