"""Commander contract v2: joint target cell and action repeat.

v1 remains available as a compatibility bridge.  v2 removes the independent
``target_x``/``target_y`` heads that cannot encode a blocked pair and adds a
discrete duration bin so one strategic command can own several native steps.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import IntEnum
from typing import Any

from .commander_contract import CommandMode, GroupMode, QueueKind


CONTRACT_VERSION = 2
MAP_CELLS = 512 * 512


class RepeatBin(IntEnum):
    ONCE = 0
    FOUR = 1
    EIGHT = 2
    SIXTEEN = 3

    @property
    def steps(self) -> int:
        return (1, 4, 8, 16)[int(self)]


ACTION_HEADS_V2 = {
    "mode": len(CommandMode),
    "group": len(GroupMode),
    "unit_slot": 4096,
    "target_slot": 4096,
    "target_cell": MAP_CELLS,
    "item_id": 1024,
    "queue": len(QueueKind),
    "repeat": len(RepeatBin),
}


def cell_from_xy(x: int, y: int) -> int:
    x, y = int(x), int(y)
    if not (0 <= x < 512 and 0 <= y < 512):
        raise ValueError("cell outside 512x512 contract map")
    return y * 512 + x


def xy_from_cell(cell: int) -> tuple[int, int]:
    cell = int(cell)
    if not (0 <= cell < MAP_CELLS):
        raise ValueError("cell outside 512x512 contract map")
    return cell % 512, cell // 512


@dataclass(frozen=True)
class CommanderActionV2:
    mode: int = int(CommandMode.NOOP)
    group: int = int(GroupMode.ALL)
    unit_slot: int = -1
    target_slot: int = -1
    target_cell: int = -1
    item_id: int = -1
    queue: int = int(QueueKind.ANY)
    repeat: int = int(RepeatBin.ONCE)

    def tuple(self) -> tuple[int, int, int, int, int, int, int, int]:
        return (self.mode, self.group, self.unit_slot, self.target_slot,
                self.target_cell, self.item_id, self.queue, self.repeat)

    @classmethod
    def from_tuple(cls, values) -> "CommanderActionV2":
        if len(values) != 8:
            raise ValueError("CommanderActionV2 expects 8 heads")
        return cls(*[int(v) for v in values])

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.mode not in {int(m) for m in CommandMode}:
            errors.append("bad mode")
        if self.group not in {int(g) for g in GroupMode}:
            errors.append("bad group")
        if self.queue not in {int(q) for q in QueueKind}:
            errors.append("bad queue")
        if self.repeat not in {int(r) for r in RepeatBin}:
            errors.append("bad repeat")
        if self.mode in (CommandMode.MOVE, CommandMode.DEFEND,
                         CommandMode.SCOUT, CommandMode.RETREAT):
            if self.target_cell < 0:
                errors.append("mode requires target cell")
        if self.mode == CommandMode.ATTACK:
            if self.target_slot < 0 and self.target_cell < 0:
                errors.append("attack requires object or cell target")
        if self.mode in (CommandMode.PRODUCE, CommandMode.BUILD):
            if self.item_id < 0:
                errors.append("production mode requires item_id")
        if self.group == GroupMode.SLOT and self.unit_slot < 0:
            errors.append("group=SLOT requires unit_slot")
        return errors

    def to_v1(self):
        """Convert to the compatibility contract for the Native adapter."""
        from .commander_contract import CommanderAction
        if self.target_cell >= 0:
            x, y = xy_from_cell(self.target_cell)
        else:
            x = y = -1
        return CommanderAction(
            mode=self.mode, group=self.group, unit_slot=self.unit_slot,
            target_slot=self.target_slot, target_x=x, target_y=y,
            item_id=self.item_id, queue=self.queue)

    def to_dict(self) -> dict[str, Any]:
        return {"version": CONTRACT_VERSION, **asdict(self)}


def masked_valid_v2(mask: dict[str, Any], action: CommanderActionV2) -> bool:
    """Validate per-head masks, including the joint map-cell mask."""
    for head, value in zip(
            ("mode", "group", "unit_slot", "target_slot", "target_cell",
             "item_id", "queue", "repeat"), action.tuple()):
        m = mask.get(head)
        if m is None:
            continue
        if head == "target_cell":
            if value < 0:
                continue
            flat = m.reshape(-1) if hasattr(m, "reshape") else m
            if value >= len(flat) or not int(flat[value]):
                return False
        elif 0 <= value < len(m) and not int(m[value]):
            return False
    return not action.validate()
