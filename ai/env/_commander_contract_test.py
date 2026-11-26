"""Small offline checks for the versioned commander action contract."""
from __future__ import annotations

import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import (ACTION_HEADS, CommandMode,  # noqa: E402
                                    CommanderAction, GroupMode, QueueKind,
                                    masked_valid)


def main() -> int:
    move = CommanderAction(
        mode=CommandMode.MOVE, group=GroupMode.ALL,
        target_x=12, target_y=34)
    assert move.validate() == []
    assert move.tuple() == (1, 0, -1, -1, 12, 34, -1, 0)
    assert CommanderAction.from_tuple(move.tuple()) == move

    attack = CommanderAction(
        mode=CommandMode.ATTACK, group=GroupMode.SLOT,
        unit_slot=7, target_slot=9)
    assert attack.validate() == []
    bad_attack = CommanderAction(
        mode=CommandMode.ATTACK, group=GroupMode.SLOT, unit_slot=7)
    assert bad_attack.validate()

    produce = CommanderAction(
        mode=CommandMode.PRODUCE, group=GroupMode.ALL,
        item_id=42, queue=QueueKind.VEHICLE)
    assert produce.validate() == []
    assert produce.to_dict()["version"] == 1

    mask = {"mode": [1] * len(CommandMode),
            "group": [1, 1, 1, 1],
            "target_x": [0] * 512, "target_y": [0] * 512}
    mask["target_x"][12] = 1
    mask["target_y"][34] = 1
    assert masked_valid(mask, move)
    move_bad = CommanderAction(
        mode=CommandMode.MOVE, target_x=11, target_y=34)
    assert not masked_valid(mask, move_bad)
    assert ACTION_HEADS["mode"] == len(CommandMode)
    print("COMMANDER_CONTRACT_OK", move.tuple(), attack.tuple(),
          produce.tuple())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
