"""Unknown cells stay clickable; only known blocked cells are masked out.

2026-10-23: ``build_v2_mask`` ANDed the passability grid with the known grid,
so every SCOUT the rule teacher picked -- the farthest cell, usually beyond the
shroud -- was illegal.  bc4 lost 316/316 presses and P7's teacher arm 631/631,
which is why the corpus held neither SCOUT nor NOOP labels.  The same AND also
told the policy which fog cells were blocked, i.e. it leaked hidden terrain.

Run: python env/test_fog_target_cell.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract_v2 import ACTION_HEADS_V2, MAP_CELLS  # noqa: E402
from env.native_commander_adapter import (  # noqa: E402
    NativeCommanderAdapter, v2_cell_valid)


class _Stub:
    _map_width = 4
    _map_height = 4
    require_known_cells = False
    _cell_valid = NativeCommanderAdapter._cell_valid
    _order_cell_ok = NativeCommanderAdapter._order_cell_ok

    def __init__(self, passable, known):
        self._passable = None if passable is None else np.asarray(passable)
        self._known_cells = None if known is None else np.asarray(known)
        self.mask = {name: np.zeros(size, dtype=np.int8)
                     for name, size in ACTION_HEADS_V2.items()}
        self.mask["mode"][0] = 1

    def build_v2_mask(self):
        return NativeCommanderAdapter.build_v2_mask(self)


def main() -> int:
    fails: list[str] = []
    checks = 0

    def check(name: str, got, want) -> None:
        nonlocal checks
        checks += 1
        if bool(got) != bool(want):
            fails.append("%s got=%s want=%s" % (name, got, want))

    passable = np.zeros((4, 4), bool)
    known = np.zeros((4, 4), bool)
    valid = v2_cell_valid(passable, known, 4, 4)
    check("fog_impassable_clickable", valid.all(), True)
    check("old_rule_would_block", bool(valid[2, 2]), True)

    known[:] = True
    passable[:] = True
    check("known_passable", v2_cell_valid(passable, known, 4, 4).all(), True)
    passable[1, 2] = False
    valid = v2_cell_valid(passable, known, 4, 4)
    check("known_blocked", valid[1, 2], False)
    check("known_other", valid[0, 0], True)

    known[3, :] = False
    valid = v2_cell_valid(passable, known, 4, 4)
    check("fog_row_clickable", valid[3, :].all(), True)
    check("known_blocked_still", valid[1, 2], False)
    check("no_passable_grid", v2_cell_valid(None, known, 4, 4).all(), True)
    check("no_known_grid_keeps_passable",
          v2_cell_valid(passable, None, 4, 4)[1, 2], False)

    stub = _Stub(passable, known)
    check("order_known_passable", stub._order_cell_ok((0, 0)), True)
    check("order_known_blocked", stub._order_cell_ok((2, 1)), False)
    check("order_fog", stub._order_cell_ok((0, 3)), True)
    check("order_oob", stub._order_cell_ok((4, 0)), False)

    cells = stub.build_v2_mask()["target_cell"]
    check("mask_len", len(cells), MAP_CELLS)
    check("mask_fog", int(cells[3 * 512 + 0]), 1)
    check("mask_known_blocked", int(cells[1 * 512 + 2]), 0)
    check("mask_known_passable", int(cells[0]), 1)

    for f in fails:
        print("TEST_FOG_DEFECT %s" % f)
    if fails:
        print("TEST_FOG_FAIL n=%d" % len(fails))
        return 1
    print("TEST_FOG_OK n=%d" % checks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
