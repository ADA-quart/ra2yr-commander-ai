"""Prism placement geometry, standalone (no engine, no gRPC).

`[PrismSupport] Range=8` (rulesmd.ini:23847) is the only reason three Prism
Towers beat three naked ones, so the placer has to put them in one ring.  These
assertions are the contract `ActionExecutor.place_pending` now uses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.actions import (_defense_spot_order, _prism_spot_order,  # noqa: E402
                         _support_spot_order)


def main() -> int:
    spots = np.array([[100, 100], [103, 100], [109, 100]], dtype=float)
    order = _prism_spot_order(spots, [(100.0, 100.0)])
    assert list(order)[-1] == 2, order          # 9 cells > Range=8
    assert list(order)[0] in (0, 1), order

    assert list(_prism_spot_order(np.array([[1, 0], [2, 0]], dtype=float),
                                  [])) == [0, 1]

    # A cell 1 cell from the standing tower is inside its footprint: demoted.
    order = _prism_spot_order(np.array([[101, 100], [105, 100]], dtype=float),
                              [(100.0, 100.0)])
    assert list(order)[0] == 1, order

    # Two standing towers: the cell between them (4 cells from each) beats a
    # cell that reaches only one tower at 7.07.
    order = _prism_spot_order(
        np.array([[104, 100], [101, 93]], dtype=float),
        [(100.0, 100.0), (108.0, 100.0)])
    assert list(order)[0] == 0, order

    # Naked when no tower stands: plain "nearest to the yard" order is kept by
    # the caller, and the helper hands back the identity permutation.
    assert list(_prism_spot_order(np.zeros((0, 2)), [(0.0, 0.0)])) == []

    # Real call-site shapes: the placement query hands back (N,1,3) leptons and
    # the standing towers are [(x, y), ...].  r26a env1 (2026-10-24) raised
    # "operands could not be broadcast together with shapes (173,1,3) (1,1,2)"
    # here from step 684 to 1020, so only the first tower ever placed.
    query = np.array([[[100.0, 100.0, 0.0]],
                      [[103.0, 100.0, 0.0]],
                      [[109.0, 100.0, 0.0]]])
    order = _prism_spot_order(query, [(100.0, 100.0)])
    assert list(order)[-1] == 2, order
    assert list(order)[0] in (0, 1), order
    assert list(_prism_spot_order(np.zeros((0, 1, 3)), [(0.0, 0.0)])) == []

    # Defense ring: the user's read of the 2026-10-25 matches was "two Prism
    # Towers and a Pill Box in one corner".  The old order was "closest to the
    # yard", which is the same cell until it is occupied.  Leptons are 256 per
    # cell, so 6 cells out from cell 100 is 25600 + 6 * 256 = 27136.
    base = (25600.0, 25600.0)
    ring = np.array([
        [[27136.0, 25600.0, 0.0]],        # 6 cells east  (angle 0)
        [[25600.0, 27136.0, 0.0]],        # 6 cells north (pi/2)
        [[24064.0, 25600.0, 0.0]],        # 6 cells west  (pi)
        [[26112.0, 25600.0, 0.0]],        # 2 cells east: footprint
        [[28672.0, 25600.0, 0.0]],        # 12 cells east: no coverage
    ])
    # Nothing stands yet: any cell on the 6-cell ring beats both off-ring ones.
    order = _defense_spot_order(ring, base, [])
    assert list(order)[0] in (0, 1, 2), order
    assert set(order[:3]) == {0, 1, 2}, order
    # A tower already covers the east arc: the west cell leaves the widest gap.
    order = _defense_spot_order(ring, base, [(106.0, 100.0)])
    assert list(order)[0] == 2, order
    # Nothing to place.
    assert list(_defense_spot_order(np.zeros((0, 3)), base, [])) == []

    # Support ring: the depot and the lab used to take the farthest free cell,
    # i.e. the frontier -- r43b/r44p rebuilt the depot four times after it was
    # shelled, each time with the lab further out (the user's "why is the lab
    # built behind the depot").  The band just inside the defense ring wins.
    spts = np.array([
        [[26752.0, 25600.0, 0.0]],        # 4.5 east
        [[25984.0, 25600.0, 0.0]],        # 1.5 east: inside the yard's own ring
        [[27904.0, 25600.0, 0.0]],        # 9 east: in front of the defenses
        [[25600.0, 26752.0, 0.0]],        # 4.5 north
        [[24448.0, 25600.0, 0.0]],        # 4.5 west
    ])
    order = _support_spot_order(spts, base, [])
    assert set(order[:3]) == {0, 3, 4}, order
    # A depot already stands 4.5 east, so the lab goes across the yard from it.
    order = _support_spot_order(spts, base, [(104.5, 100.0)])
    assert list(order)[0] == 4, order
    assert list(_support_spot_order(np.zeros((0, 3)), base, [])) == []

    print("GEOMETRY_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
