"""Commander contract v2: joint target cell and action repeat.

v1 remains available as a compatibility bridge.  v2 removes the independent
``target_x``/``target_y`` heads that cannot encode a blocked pair and adds a
discrete duration bin so one strategic command can own several native steps.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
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


#: fine-cell side of one coarse block (64 blocks per axis over the 512 grid)
CELL_BLOCK = 8


def _coarse_block_legal(flat, x: int, y: int, size: int) -> bool:
    """True when the 8x8 block containing `cell` has any legal fine cell.

    This is exactly what the learner is trained on and what the executor can
    reach: `train_commander_bc_v2.coarse_mask` down-samples the mask with
    ``.any()``, and `eval_commander_v2` resolves the chosen block to the nearest
    legal fine cell inside it.  Fine-bit legality is the wrong question -- a
    unit standing on a masked cell still tells the policy which block to press.
    """
    top = ((y // CELL_BLOCK) * CELL_BLOCK) * 512 + \
        ((x // CELL_BLOCK) * CELL_BLOCK)
    for dy in range(CELL_BLOCK):
        row = top + dy * 512
        if row >= size:
            break
        for dx in range(CELL_BLOCK):
            index = row + dx
            if index >= size:
                break
            if int(flat[index]):
                return True
    return False


def label_with_target_cell(action: CommanderActionV2, mask: dict[str, Any],
                           object_cell) -> CommanderActionV2:
    """Attach the fine map cell of an object target to a recorded label.

    The rule teacher presses ATTACK with `target_slot` only, and the recorder
    builds `target_cell` from `target_x`/`target_y` -- which no attack branch
    sets -- so `commander_bc3.npz` holds 2164 attack labels with no cell and
    145 cell labels that are all one constant.  The cell head therefore carries
    no information about where an army is sent, and the deployed actor cannot
    be scored on it.

    Only the stored label is enriched.  The caller keeps `execute`, its
    `masked_valid_v2` check and its hold-sampling identity on the un-enriched
    tuple, so the engine sees the same press and one decision is still one
    label.  The stored value is the FINE index (`y * 512 + x`): the BC loader
    does the coarse-ification, so coarse-ifying here would down-sample twice.

    A label is left alone when the slot cannot be resolved, when the resolved
    coordinate leaves the contract map, or when the whole coarse block is
    illegal -- such a cell is neither supervisable nor reachable, and the
    adapter resolves the object itself (`_attack` reads the slot and only falls
    back to a cell), so a slot-only label stays correct.  A missing
    `mask["target_cell"]` entry is read as "unconstrained", the same way
    `masked_valid_v2` treats a missing head mask, so the cell is attached.
    """
    if action.target_cell >= 0 or action.target_slot < 0:
        return action
    try:
        x, y = object_cell(int(action.target_slot))
        x, y = int(x), int(y)
    except (IndexError, KeyError, TypeError, ValueError):
        return action
    if not (0 <= x < 512 and 0 <= y < 512):
        return action
    cell = y * 512 + x
    m = mask.get("target_cell")
    if m is not None:
        flat = m.reshape(-1) if hasattr(m, "reshape") else m
        try:
            size = len(flat)
        except TypeError:
            return action
        if cell >= size:
            return action
        if not int(flat[cell]) and not _coarse_block_legal(flat, x, y, size):
            return action
    return replace(action, target_cell=cell)
