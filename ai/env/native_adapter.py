"""Translate Tensor Core policy I/O to the native ra2yrcpp bridge.

This is the sim2real boundary, not part of the tensor simulator.  It keeps
native object pointers and tensor entity slots explicit so a target index can
never silently point at a different game object after a snapshot reorder.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Optional

import torch
import numpy as np

from .faststate import passable_mask
from .tensor_core import (ATTACK, HARVEST, MOVE, RETURN, STOP, TensorCore,
                          TensorCoreConfig, TypeTable)
from .tensor_snapshot import snapshot_to_state


# ra2yrproto.ra2yr.UnitAction values used by the fast command ring.
NATIVE_MOVE = 6
NATIVE_ATTACK = 8
NATIVE_STOP = 10
NATIVE_MISSION_HARVEST = 10
NATIVE_MISSION_RETURN = 12


@dataclass(frozen=True)
class NativeTypeCommand:
    """The three IDs needed by FastState.enqueue_produce()."""
    pointer_self: int
    array_index: int
    rtti: int


def _normalize_type_name(value: object) -> str:
    return re.sub(r"[\s._\-]+", "", str(value or "")).lower()


def build_type_commands(state_manager, type_specs,
                        kind_filter=None) -> tuple[dict[int, NativeTypeCommand],
                                                   list[str]]:
    """Resolve Tensor type ids to native TechnoType command IDs.

    Matching is exact after normalizing case and punctuation.  Ambiguous or
    missing names are returned instead of guessing a pointer; the caller can
    then use an explicit override catalog.
    """
    all_types = list(state_manager.query_type_class(p=".+"))
    if kind_filter is not None:
        all_types = [t for t in all_types if getattr(t, "type", None)
                     in kind_filter]
    by_name: dict[str, list] = {}
    for native in all_types:
        key = _normalize_type_name(getattr(native, "name", ""))
        if key:
            by_name.setdefault(key, []).append(native)
    commands: dict[int, NativeTypeCommand] = {}
    missing: list[str] = []
    for type_id, spec in enumerate(type_specs):
        candidates = (getattr(spec, "display_name", ""),
                      getattr(spec, "section", ""),
                      getattr(spec, "name", ""))
        selected = None
        for candidate in candidates:
            key = _normalize_type_name(candidate)
            matches = by_name.get(key, [])
            if len(matches) == 1:
                selected = matches[0]
                break
            if len(matches) > 1:
                break
        if selected is None:
            missing.append(str(getattr(spec, "section", "") or
                               getattr(spec, "name", "")))
            continue
        commands[type_id] = NativeTypeCommand(
            pointer_self=int(selected.pointer_self),
            array_index=int(selected.array_index),
            rtti=int(selected.type),
        )
    return commands, missing


class NativeTensorAdapter:
    """One-instance state/action adapter for the original game.

    ``type_map`` maps a native TechnoType pointer to a Tensor Core type id.
    ``house_to_player`` maps a native House pointer to player 0/1.
    ``type_commands`` is optional and is only needed to dispatch production.
    """

    def __init__(self, faststate, type_specs, type_map: Mapping[int, int],
                 house_to_player: Mapping[int, int],
                 type_commands: Optional[Mapping[int, NativeTypeCommand]] = None,
                 team_of_player: Optional[Mapping[int, int]] = None,
                 max_entities: int = 4096,
                 map_width: int = 64,
                 map_height: int = 64,
                 map_data=None,
                 use_global_path: bool = False,
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.fs = faststate
        self.type_specs = tuple(type_specs)
        self.type_table = TypeTable(torch.device(device), self.type_specs)
        self.cfg = TensorCoreConfig(
            batch_size=1, max_entities=int(max_entities), grid=64,
            map_width=int(map_width), map_height=int(map_height),
            device=device, use_global_path=bool(use_global_path),
        )
        self.core = TensorCore(self.cfg, type_specs=self.type_specs)
        self.type_map = {int(k): int(v) for k, v in type_map.items()}
        self.house_to_player = {int(k): int(v)
                                for k, v in house_to_player.items()}
        self.team_of_player = dict(team_of_player or {0: 0, 1: 1})
        self.type_commands = {
            int(k): v for k, v in (type_commands or {}).items()
        }
        self.map_data = map_data
        self.map_seq = -1
        self.last_map_grid = None
        self._passable_mask = None
        self.last_snapshot = None
        self.slot_pointers: list[int] = []
        self.player_to_house: dict[int, int] = {}

    def _ensure_map_shape(self, width: int, height: int) -> None:
        width, height = int(width), int(height)
        if width <= 0 or height <= 0:
            raise ValueError("map dimensions must be positive")
        if (width, height) == (self.cfg.map_width, self.cfg.map_height):
            return
        self.cfg.map_width = width
        self.cfg.map_height = height
        self.core = TensorCore(self.cfg, type_specs=self.type_specs)
        self.map_seq = -1

    @staticmethod
    def _mask_from_native_grid(grid) -> np.ndarray:
        return passable_mask(grid)

    def observe(self):
        """Read a native snapshot and install it into the Tensor Core."""
        snap = self.fs.read()
        if snap is None:
            return None
        self.last_snapshot = snap
        grid = None
        reader = getattr(self.fs, "read_map_grid", None)
        map_seq = int(snap.get("map_seq", 0)) if hasattr(snap, "get") else 0
        if reader is not None and map_seq != self.map_seq:
            grid = reader()
            if grid is not None:
                self._ensure_map_shape(grid["width"], grid["height"])
                self.map_seq = int(grid.get("map_seq", map_seq))
                self.last_map_grid = grid
                self._passable_mask = self._mask_from_native_grid(grid)
        if (self.last_map_grid is not None and
                (self.cfg.map_width, self.cfg.map_height) !=
                (self.last_map_grid["width"], self.last_map_grid["height"])):
            self._ensure_map_shape(
                self.last_map_grid["width"], self.last_map_grid["height"])
        if self.last_map_grid is None and self.map_data is not None:
            self._ensure_map_shape(self.map_data.width, self.map_data.height)
        objs = snap["objects"]
        self.slot_pointers = [
            int(objs[i, 0]) for i in range(min(len(objs), self.cfg.max_entities))
        ]
        state = snapshot_to_state(
            snap, self.type_map, self.house_to_player, self.type_table,
            self.cfg.max_entities, device=self.cfg.device,
            team_of_player=self.team_of_player,
            map_width=self.cfg.map_width,
            map_height=self.cfg.map_height,
        )
        self.core.state = state
        if self.last_map_grid is not None:
            self.core.set_passable(self._passable_mask)
            if "tiberium_value" in self.last_map_grid:
                ore = torch.as_tensor(
                    self.last_map_grid["tiberium_value"],
                    dtype=torch.float32, device=self.cfg.device)
                state.ore[0].copy_(ore)
        elif self.map_data is not None:
            # A parsed map can at least identify outside-map holes without
            # guessing terrain/overlay semantics.
            if self._passable_mask is None:
                self._passable_mask = self.map_data.tile_ids >= 0
            self.core.set_passable(self._passable_mask)
        self.player_to_house = {
            p: h for h, p in self.house_to_player.items()
            if 0 <= p < self.cfg.players
        }
        return self.core.observe()

    @torch.no_grad()
    def _nearest_ore(self, slot: int) -> Optional[tuple[float, float]]:
        s = self.core.state
        cells = torch.nonzero(s.ore[0] > 1e-6, as_tuple=False)
        if cells.numel() == 0:
            return None
        px = cells[:, 1].float() + 0.5
        py = cells[:, 0].float() + 0.5
        d2 = ((px - s.x[0, slot]) ** 2 +
              (py - s.y[0, slot]) ** 2)
        j = int(d2.argmin())
        return float(px[j]), float(py[j])

    @torch.no_grad()
    def _nearest_refinery(self, slot: int) -> Optional[int]:
        s = self.core.state
        if slot >= s.type_id.shape[1]:
            return None
        typ = s.type_id[0].clamp(0, self.type_table.n_types - 1)
        owner = int(s.owner[0, slot])
        refs = (self.type_table.refinery[typ] & s.alive[0] &
                (s.owner[0] == owner))
        slots = torch.nonzero(refs).flatten()
        if slots.numel() == 0:
            return None
        d2 = ((s.x[0, slots] - s.x[0, slot]) ** 2 +
              (s.y[0, slots] - s.y[0, slot]) ** 2)
        return int(slots[int(d2.argmin())])

    @staticmethod
    def _lepton(value: float) -> int:
        return int(round(float(value) * 256.0))

    def dispatch(self, entity_action: torch.Tensor,
                 move_target: torch.Tensor,
                 attack_target: torch.Tensor,
                 build_type: torch.Tensor) -> dict:
        """Translate one policy action row into shared-memory commands."""
        s = self.core.state
        if s is None or not self.slot_pointers:
            return {"commands": 0, "skipped": "no snapshot"}
        n = min(int(entity_action.shape[1]), len(self.slot_pointers))
        commands = 0
        skipped = 0
        action = entity_action[0, :n].detach().cpu().tolist()
        moves = move_target[0, :n].detach().cpu().tolist()
        targets = attack_target[0, :n].detach().cpu().tolist()
        alive = s.alive[0, :n].detach().cpu().tolist()

        move_groups: dict[tuple[int, int, int], list[int]] = {}
        attack_groups: dict[int, list[int]] = {}
        harvest_groups: dict[tuple[int, int], list[int]] = {}
        return_groups: dict[int, list[int]] = {}
        stop_objects: list[int] = []
        for slot, op in enumerate(action):
            if not alive[slot] or not self.slot_pointers[slot]:
                continue
            ptr = self.slot_pointers[slot]
            if op == MOVE:
                x = int(round(float(moves[slot][0]) * 256.0))
                y = int(round(float(moves[slot][1]) * 256.0))
                move_groups.setdefault((x, y, 0), []).append(ptr)
            elif op == ATTACK:
                target_slot = int(targets[slot])
                if 0 <= target_slot < len(self.slot_pointers):
                    target_ptr = self.slot_pointers[target_slot]
                    if target_ptr:
                        attack_groups.setdefault(target_ptr, []).append(ptr)
                    else:
                        skipped += 1
                else:
                    skipped += 1
            elif op == HARVEST:
                target = (
                    float(moves[slot][0]), float(moves[slot][1]))
                tx, ty = int(target[0]), int(target[1])
                has_ore = (
                    0 <= tx < self.cfg.map_width and
                    0 <= ty < self.cfg.map_height and
                    float(s.ore[0, ty, tx]) > 1e-6
                )
                if not has_ore:
                    target = self._nearest_ore(slot)
                if target is None:
                    skipped += 1
                    continue
                key = (self._lepton(target[0]), self._lepton(target[1]))
                harvest_groups.setdefault(key, []).append(ptr)
            elif op == RETURN:
                refinery_slot = self._nearest_refinery(slot)
                if (refinery_slot is None or
                        refinery_slot >= len(self.slot_pointers)):
                    skipped += 1
                    continue
                refinery_ptr = self.slot_pointers[refinery_slot]
                if not refinery_ptr:
                    skipped += 1
                    continue
                return_groups.setdefault(refinery_ptr, []).append(ptr)
            elif op == STOP:
                stop_objects.append(ptr)

        for (x, y, z), ptrs in move_groups.items():
            seq = self.fs.enqueue_unit_order(
                NATIVE_MOVE, ptrs, x=x, y=y, z=z, has_coordinates=True)
            commands += 1 if seq else 0
            skipped += 0 if seq else len(ptrs)
        for target_ptr, ptrs in attack_groups.items():
            seq = self.fs.enqueue_unit_order(
                NATIVE_ATTACK, ptrs, target_object=target_ptr,
                has_coordinates=False)
            commands += 1 if seq else 0
            skipped += 0 if seq else len(ptrs)
        mission_enqueue = getattr(self.fs, "enqueue_unit_mission", None)
        for (x, y), ptrs in harvest_groups.items():
            if mission_enqueue is not None:
                seq = mission_enqueue(
                    NATIVE_MISSION_HARVEST, ptrs, x=x, y=y, z=0,
                    has_coordinates=True)
            else:
                # Compatibility with an older test double: harvesting starts
                # with a move onto the ore cell.
                seq = self.fs.enqueue_unit_order(
                    NATIVE_MOVE, ptrs, x=x, y=y, z=0,
                    has_coordinates=True)
            commands += 1 if seq else 0
            skipped += 0 if seq else len(ptrs)
        for target_ptr, ptrs in return_groups.items():
            if mission_enqueue is not None:
                seq = mission_enqueue(
                    NATIVE_MISSION_RETURN, ptrs, target_object=target_ptr,
                    has_coordinates=False)
            else:
                # Never fake Return as Attack.  An old bridge without the
                # mission op must be upgraded before harvester economy runs.
                seq = 0
            commands += 1 if seq else 0
            skipped += 0 if seq else len(ptrs)
        if stop_objects:
            seq = self.fs.enqueue_unit_order(
                NATIVE_STOP, stop_objects, has_coordinates=False)
            commands += 1 if seq else 0
            skipped += 0 if seq else len(stop_objects)

        # Production is one command per active player/type.  The catalog must
        # be supplied by the native type discovery layer; no guessed pointers.
        for player in range(self.cfg.players):
            type_id = int(build_type[0, player].item())
            if type_id < 0:
                continue
            command = self.type_commands.get(type_id)
            if command is None:
                skipped += 1
                continue
            seq = self.fs.enqueue_produce(
                command.pointer_self, command.array_index, command.rtti)
            commands += 1 if seq else 0
            skipped += 0 if seq else 1
        return {"commands": commands, "skipped": skipped}

