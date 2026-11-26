"""grid[1] must be the OR of its fine cells, and flags must survive encoding."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from env.commander_observation import (_resize_map,  # noqa: E402
                                       _resize_map_max,
                                       CommanderObsConfig,
                                       CommanderObservationEncoder)
from env.native_commander_adapter import OBJECT_DISCOVERED  # noqa: E402

MAP = 512


def _snapshot() -> dict:
    houses = np.zeros((2, 16), dtype=np.uint32)
    houses[0, 0] = 0x100
    houses[0, 4] = 2
    houses[1, 0] = 0x200
    objects = np.zeros((3, 16), dtype=np.uint32)
    objects[0, :7] = (0x4000, 0x3000, 0x100, 3 * 256, 3 * 256, 500, 1)
    objects[1, :7] = (0x4001, 0x3001, 0x200, 45 * 256, 60 * 256, 500,
                      1 | OBJECT_DISCOVERED)
    objects[2, :7] = (0, 0x3001, 0x200, 10 * 256, 10 * 256, 500,
                      1 | OBJECT_DISCOVERED)
    return {"frame": 100, "stage": 2, "map_width": MAP, "map_height": MAP,
            "houses": houses, "objects": objects}


def main() -> int:
    known = np.zeros((MAP, MAP), dtype=bool)
    known[3, 3] = True                      # centre of coarse block (0, 0)
    known[8 * 5 + 5, 8 * 7 + 4] = True      # inside coarse block (5, 7)
    centre = _resize_map(known, 64)
    block = _resize_map_max(known, 64)
    checks = [
        ("centre-sample-misses", float(centre[0, 0]), 0.0),
        ("block-max-finds-it", float(block[0, 0]), 1.0),
        ("block-max-offset", float(block[5, 7]), 1.0),
        ("no-spread", float(block.sum()), 2.0),
    ]
    bad = [n for n, got, want in checks if got != want]
    for n, got, want in checks:
        print("TEST_FAIRNESS %-22s got=%s want=%s %s"
              % (n, got, want, "ok" if got == want else "FAIL"))
    if bad:
        print("TEST_FAIRNESS_FAIL %s" % bad)
        return 1

    cfg = CommanderObsConfig(max_entities=16)
    enc = CommanderObservationEncoder(cfg, type_ids={0x3000: 3, 0x3001: 4})
    snap = _snapshot()
    out = enc.encode(snap, {"width": MAP, "height": MAP, "known": known},
                     own_house=0x100)
    assert "entity_flags" in out, sorted(out)
    flags = out["entity_flags"]
    assert flags.dtype == np.int32, flags.dtype
    assert flags.shape == (cfg.max_entities,), flags.shape
    alive = np.nonzero(out["entity_mask"])[0]
    assert list(alive) == [0, 1], alive
    words = [1, 1 | OBJECT_DISCOVERED]
    assert [int(flags[i]) for i in alive] == words, flags[alive]
    assert int(flags[2]) == 0, flags[2]
    assert float(out["grid"][1, 0, 0]) == 1.0
    assert float(out["grid"][1, 5, 7]) == 1.0
    assert float(out["grid"][1].sum()) == 2.0

    no_map = enc.encode(snap, None, own_house=0x100)
    assert "entity_flags" in no_map, sorted(no_map)
    assert no_map["entity_flags"].dtype == np.int32
    assert (no_map["entity_flags"][~no_map["entity_mask"]] == 0).all()
    assert [int(no_map["entity_flags"][i]) for i in alive] == words
    print("TEST_FAIRNESS flags=%s grid1=%s"
          % (list(flags[:3]), out["grid"][1].sum()))
    print("TEST_FAIRNESS_OK n=%d" % len(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
