"""Versioned high-level action contract for the LAN opponent.

The old RA2Env action was a single categorical choice such as ATTACK or
HOLD.  That cannot express "send three tanks left, defend the refinery with
infantry, and keep the war factory producing tanks".  This contract separates
the decision into a small number of heads while keeping the Native engine as
the low-level executor.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import IntEnum
from typing import Any


CONTRACT_VERSION = 1


class CommandMode(IntEnum):
    NOOP = 0
    MOVE = 1
    ATTACK = 2
    DEFEND = 3
    HARVEST = 4
    RETURN = 5
    PRODUCE = 6
    BUILD = 7
    SCOUT = 8
    RETREAT = 9
    DEPLOY = 10
    # Sidebar wrench on one own damaged structure, addressed by its map cell.
    # The engine repairs it over time and charges credits per step; this is not
    # an engineer, which is a unit that is consumed on entry.
    REPAIR = 11


class GroupMode(IntEnum):
    ALL = 0
    INFANTRY = 1
    VEHICLES = 2
    SLOT = 3


class QueueKind(IntEnum):
    ANY = 0
    BUILDING = 1
    INFANTRY = 2
    VEHICLE = 3
    AIRCRAFT = 4


ACTION_HEADS = {
    "mode": len(CommandMode),
    "group": len(GroupMode),
    "unit_slot": 4096,
    "target_slot": 4096,
    "target_x": 512,
    "target_y": 512,
    "item_id": 1024,
    "queue": len(QueueKind),
}


@dataclass(frozen=True)
class CommanderAction:
    """One policy decision, before translation to Native commands.

    ``target_slot`` is a stable per-snapshot object slot, not a native pointer.
    The adapter must resolve it through the same snapshot generation.
    Coordinates are in cell units; -1 means "not present".
    """

    mode: int = int(CommandMode.NOOP)
    group: int = int(GroupMode.ALL)
    unit_slot: int = -1
    target_slot: int = -1
    target_x: int = -1
    target_y: int = -1
    item_id: int = -1
    queue: int = int(QueueKind.ANY)

    def tuple(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (self.mode, self.group, self.unit_slot, self.target_slot,
                self.target_x, self.target_y, self.item_id, self.queue)

    @classmethod
    def from_tuple(cls, values) -> "CommanderAction":
        if len(values) != 8:
            raise ValueError("CommanderAction expects 8 heads")
        return cls(*[int(v) for v in values])

    def to_dict(self) -> dict[str, Any]:
        return {"version": CONTRACT_VERSION, **asdict(self)}

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.mode not in {int(m) for m in CommandMode}:
            errors.append("bad mode")
        if self.group not in {int(g) for g in GroupMode}:
            errors.append("bad group")
        if self.queue not in {int(q) for q in QueueKind}:
            errors.append("bad queue")
        if self.mode in (CommandMode.MOVE, CommandMode.DEFEND,
                         CommandMode.SCOUT, CommandMode.RETREAT,
                         CommandMode.REPAIR):
            if self.target_x < 0 or self.target_y < 0:
                errors.append("mode requires target cell")
        if self.mode == CommandMode.ATTACK:
            if self.target_slot < 0 and (
                    self.target_x < 0 or self.target_y < 0):
                errors.append("attack requires object or cell target")
        if self.mode in (CommandMode.PRODUCE, CommandMode.BUILD):
            if self.item_id < 0:
                errors.append("production mode requires item_id")
        if self.group == GroupMode.SLOT and self.unit_slot < 0:
            errors.append("group=SLOT requires unit_slot")
        return errors


def masked_valid(mask: dict[str, Any], action: CommanderAction) -> bool:
    """Check per-head masks supplied by the Native adapter."""
    for head, value in zip(
            ("mode", "group", "unit_slot", "target_slot", "target_x", "target_y",
             "item_id", "queue"),
            action.tuple()):
        m = mask.get(head)
        if m is not None and 0 <= value < len(m) and not int(m[value]):
            return False
    return not action.validate()

