"""Offline fairness checks for the policy observation view."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.fair_observation import FairObservationView  # noqa: E402


def make_snapshot():
    houses = np.zeros((2, 16), dtype=np.uint32)
    houses[0, 0] = 0x100
    houses[0, 4] = 2
    houses[1, 0] = 0x200
    objects = np.zeros((3, 16), dtype=np.uint32)
    objects[0, :7] = (0x1000, 0x3000, 0x100,
                      1 * 256, 1 * 256, 100, 1)
    objects[1, :7] = (0x2000, 0x3001, 0x200,
                      5 * 256, 5 * 256, 100, 1)  # hidden
    objects[2, :7] = (0x2001, 0x3002, 0x200,
                      6 * 256, 6 * 256, 100,
                      1 | (1 << 8))  # discovered
    return {
        "seq": 4, "frame": 10, "map_seq": 1,
        "map_width": 8, "map_height": 8,
        "houses": houses, "objects": objects,
        "factories": np.zeros((0, 8), dtype=np.uint32),
    }


def main() -> int:
    view = FairObservationView()
    snap = make_snapshot()
    grid = {
        "map_seq": 1, "width": 8, "height": 8,
        "quick": np.ones((8, 8), dtype=np.uint8),
        "passability": np.zeros((8, 8), dtype=np.uint8),
        "tiberium_value": np.zeros((8, 8), dtype=np.int32),
    }
    obs = view.filter(snap, grid)
    view.assert_fair(obs)
    objects = obs.snapshot["objects"]
    assert objects[0, 0] == 0x1000
    assert objects[1, 0] == 0           # hidden enemy is removed
    assert objects[2, 0] == 0x2001      # discovered enemy remains
    assert obs.map_grid["known"][1, 1]
    assert not obs.map_grid["known"][5, 5]

    known = np.zeros((8, 8), dtype=bool)
    known[5, 5] = True
    obs2 = view.filter(snap, grid, known_cells=known)
    assert obs2.map_grid["known"][5, 5]
    # Own units always reveal their local footprint, even when the native
    # shroud grid is stale or unavailable.
    assert obs2.map_grid["known"][1, 1]

    print("FAIR_OBSERVATION_OK",
          "visible_objects=%d" % int(obs.visible_objects.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
