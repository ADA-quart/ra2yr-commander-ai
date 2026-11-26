"""Small deterministic grid pathfinder for the ML engine and oracle tools.

This is intentionally independent of the native game: it provides a global
route primitive that can be compared against ``MapClass::PathfindingFind``
without changing the Tensor Core's batched local-steering kernel.
"""
from __future__ import annotations

from heapq import heappop, heappush
from math import sqrt
from typing import Iterable, Optional

import numpy as np


Cell = tuple[int, int]

_DIAGONAL = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, sqrt(2.0)), (1, -1, sqrt(2.0)),
    (-1, 1, sqrt(2.0)), (-1, -1, sqrt(2.0)),
)


class PathError(RuntimeError):
    """Raised when a legal route cannot be represented by the grid."""


def _neighbors(x: int, y: int, passable: np.ndarray,
               diagonal: bool) -> Iterable[tuple[int, int, float]]:
    h, w = passable.shape
    for dx, dy, cost in _DIAGONAL:
        if not diagonal and dx and dy:
            continue
        nx, ny = x + dx, y + dy
        if not (0 <= nx < w and 0 <= ny < h) or not passable[ny, nx]:
            continue
        # Do not cut through the corner of two blocked orthogonal cells.
        if dx and dy:
            if not passable[y, nx] or not passable[ny, x]:
                continue
        yield nx, ny, cost


def a_star(passable: np.ndarray, start: Cell, goal: Cell,
           *, diagonal: bool = True,
           max_expansions: int = 500_000) -> list[Cell]:
    """Find a shortest 8-connected route on a boolean passability grid.

    The returned list includes both endpoints.  ``start == goal`` returns a
    one-cell route.  A blocked or disconnected goal raises ``PathError``.
    The function is deterministic: equal-cost nodes are ordered by ``(x,y)``.
    """
    p = np.asarray(passable, dtype=np.bool_)
    if p.ndim != 2:
        raise ValueError("passable must be [H,W]")
    sx, sy = int(start[0]), int(start[1])
    gx, gy = int(goal[0]), int(goal[1])
    h, w = p.shape
    if not (0 <= sx < w and 0 <= sy < h and 0 <= gx < w and 0 <= gy < h):
        raise PathError("start or goal is outside the map")
    if not p[sy, sx] or not p[gy, gx]:
        raise PathError("start or goal is blocked")
    if (sx, sy) == (gx, gy):
        return [(sx, sy)]

    def heuristic(x: int, y: int) -> float:
        dx, dy = abs(gx - x), abs(gy - y)
        if diagonal:
            return max(dx, dy) + (sqrt(2.0) - 1.0) * min(dx, dy)
        return float(dx + dy)

    start_node = (sx, sy)
    open_heap: list[tuple[float, float, int, int]] = [
        (heuristic(sx, sy), 0.0, sx, sy)]
    came_from: dict[Cell, Cell] = {}
    cost: dict[Cell, float] = {start_node: 0.0}
    expansions = 0
    while open_heap:
        _, current_cost, x, y = heappop(open_heap)
        node = (x, y)
        if current_cost != cost.get(node):
            continue
        if node == (gx, gy):
            route = [node]
            while route[-1] != start_node:
                route.append(came_from[route[-1]])
            route.reverse()
            return route
        expansions += 1
        if expansions > max_expansions:
            raise PathError("A* expansion budget exhausted")
        for nx, ny, step_cost in _neighbors(x, y, p, diagonal):
            nxt = (nx, ny)
            new_cost = current_cost + step_cost
            if new_cost >= cost.get(nxt, float("inf")):
                continue
            cost[nxt] = new_cost
            came_from[nxt] = node
            heappush(open_heap,
                     (new_cost + heuristic(nx, ny), new_cost, nx, ny))
    raise PathError("no route to goal")


def next_step(path: list[Cell], current: Cell) -> Optional[Cell]:
    """Return the next waypoint after ``current`` in a planned route."""
    if not path:
        return None
    if path[0] == current:
        return path[1] if len(path) > 1 else None
    # Exact current cells are expected; searching keeps this helper useful
    # when the caller supplies a route that has already advanced.
    for i, cell in enumerate(path):
        if cell == current:
            return path[i + 1] if i + 1 < len(path) else None
    return path[0]

