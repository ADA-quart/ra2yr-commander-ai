"""Offline checks for the global grid pathfinder."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.pathfinding import PathError, a_star, next_step  # noqa: E402


def main() -> int:
    p = np.ones((12, 16), dtype=bool)
    p[2:10, 7] = False
    route = a_star(p, (2, 6), (14, 6))
    assert route[0] == (2, 6)
    assert route[-1] == (14, 6)
    assert all(p[y, x] for x, y in route)
    assert len(route) >= abs(14 - 2) + 1
    assert next_step(route, (2, 6)) == route[1]

    # Diagonal cutting through a pair of blocked orthogonal cells is illegal.
    corner = np.ones((4, 4), dtype=bool)
    corner[1, 2] = False
    corner[2, 1] = False
    route2 = a_star(corner, (1, 1), (2, 2), diagonal=True)
    assert route2[0] == (1, 1) and route2[-1] == (2, 2)
    assert route2[1] != (2, 2)
    assert all(corner[y, x] for x, y in route2)

    blocked_goal = p.copy()
    blocked_goal[11, 0] = False
    try:
        a_star(blocked_goal, (0, 0), (0, 11), diagonal=False)
    except PathError:
        pass
    else:
        raise AssertionError("blocked map unexpectedly produced a route")

    print("PATHFINDING_OK route", len(route), "corner", route2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

