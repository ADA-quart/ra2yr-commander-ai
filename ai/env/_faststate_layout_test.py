"""Offline ABI test for the extended FastState shared-memory layout."""
from __future__ import annotations

import mmap
import struct
import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.faststate import (FACTORY_OFFSET, HEADER, HOUSE, MAP_CELL,  # noqa: E402
                           MAP_OFFSET, OBJECT, OBJECT_EXT_OFFSET, SIZE,
                           FastState, passable_mask)


def main() -> int:
    port = 65431
    tag = "ra2fast_%d" % port
    owner = mmap.mmap(-1, SIZE, tagname=tag)
    try:
        width, height, map_seq = 4, 3, 7
        meta = width | (height << 10) | (map_seq << 20)
        struct.pack_into("<16I", owner, 0,
                         2, 123, 1, 1, 1, 2, 0, 0, 0, 0, 63, 0, 0, 0, 0,
                         meta)
        struct.pack_into("<6I", owner, HEADER,
                         0x1001, 4321, 100, 20, 2, 0)
        struct.pack_into("<f", owner, HEADER + 5 * 4, 0.75)
        struct.pack_into("<11I", owner, HEADER + HOUSE,
                         0x2001, 0x3001, 0x1001, 256, 512, 900, 1,
                         0, 0, 0, 10)
        ext = OBJECT_EXT_OFFSET
        struct.pack_into("<4f4I", owner, ext, 10.0, 20.0, 0.0, 0.0,
                         3, 0, 0, 0)
        struct.pack_into("<8I", owner, FACTORY_OFFSET,
                         0x1001, 0x4001, 20, 0, 0x9001, 0x9002, 0, 0)
        cell = MAP_OFFSET
        struct.pack_into("<8B", owner, cell, 0, 1, 5, 0, 0, 3, 1, 0)
        struct.pack_into("<i", owner, cell + 8, 77)

        fs = FastState(port)
        assert fs.open(timeout=0.2), "shared-memory mapping did not open"
        try:
            snap = fs.read()
            assert snap is not None
            assert abs(float(snap["power_ratio"][0]) - 0.75) < 1e-6
            assert np.allclose(snap["cargo_types"][0], [10, 20, 0, 0])
            assert abs(float(snap["cargo"][0]) - 30.0) < 1e-6
            assert int(snap["object_ext_flags"][0]) == 3
            assert int(snap["factory_queue"][0, 0]) == 0x9001
            grid = fs.read_map_grid()
            assert grid is not None
            assert int(grid["tiberium_value"][0, 0]) == 77
            assert grid["tiberium_value"].shape == (height, width)
            assert MAP_CELL == 12
        finally:
            fs.close()
    finally:
        owner.close()
    # Calibrated walkability: quick alone is neither necessary (p=0 and p=5 at
    # quick=0 were walked into) nor sufficient (Water and OutsideMap read
    # quick=1 and the engine refused even from one panel away) --
    # ai/runs/passable_class{1,2,3}.out.log, 2026-10-21, 34 probes.
    pm_p = np.array([[0, 1, 2, 3, 3, 4, 5, 6, 7, 0xFF]], dtype=np.uint8)
    pm_q = np.array([[0, 0, 1, 0, 1, 0, 0, 1, 1, 1]], dtype=np.uint8)
    expect = np.array([[1, 1, 0, 0, 0, 0, 1, 0, 0, 0]], dtype=bool)
    got = passable_mask({"height": 1, "width": 9,
                         "passability": pm_p, "quick": pm_q})
    assert np.array_equal(got, expect), (got.astype(int).tolist(),
                                         expect.astype(int).tolist())
    # A grid with no passability plane stays all-walkable (offline maps).
    assert bool(passable_mask({"height": 2, "width": 3,
                               "quick": np.zeros((2, 3), np.uint8)}).all())
    print("FASTSTATE_LAYOUT_OK cargo=30 power=0.75 tiberium=77 "
          "passable=%s" % got.astype(int).tolist()[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
