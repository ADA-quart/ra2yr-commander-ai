"""Offline checks for joint target-cell + action-repeat contract v2."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode, GroupMode  # noqa: E402
from env.commander_contract_v2 import (ACTION_HEADS_V2,  # noqa: E402
                                       CommanderActionV2, RepeatBin,
                                       cell_from_xy, masked_valid_v2,
                                       xy_from_cell)


def main() -> int:
    cell = cell_from_xy(12, 34)
    assert xy_from_cell(cell) == (12, 34)
    action = CommanderActionV2(
        mode=CommandMode.MOVE, group=GroupMode.ALL,
        target_cell=cell, repeat=RepeatBin.EIGHT)
    assert action.validate() == []
    assert action.to_v1().target_x == 12
    assert action.to_v1().target_y == 34
    assert action.repeat == int(RepeatBin.EIGHT)
    assert RepeatBin.EIGHT.steps == 8
    assert CommanderActionV2.from_tuple(action.tuple()) == action

    mask = {
        "mode": [1] * ACTION_HEADS_V2["mode"],
        "group": [1] * ACTION_HEADS_V2["group"],
        "unit_slot": [1] * ACTION_HEADS_V2["unit_slot"],
        "target_slot": [1] * ACTION_HEADS_V2["target_slot"],
        "target_cell": np.ones(ACTION_HEADS_V2["target_cell"], dtype=np.int8),
        "item_id": [1] * ACTION_HEADS_V2["item_id"],
        "queue": [1] * ACTION_HEADS_V2["queue"],
        "repeat": [1] * ACTION_HEADS_V2["repeat"],
    }
    assert masked_valid_v2(mask, action)
    mask["target_cell"][cell] = 0
    assert not masked_valid_v2(mask, action)
    print("COMMANDER_CONTRACT_V2_OK", action.to_dict(),
          "target_cell", cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
