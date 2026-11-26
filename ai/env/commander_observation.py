"""Fixed-size, fair observation tensors for the 8-head commander."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from .commander_contract import QueueKind
from .faststate import passable_mask


@dataclass(frozen=True)
class CommanderObsConfig:
    max_entities: int = 512
    grid_size: int = 64
    global_dim: int = 16
    max_type_id: int = 1024


ENTITY_DIM = 10
GRID_CHANNELS = 4
# Layout version of the tensors `encode` returns, owned here so a writer module
# cannot stamp a version that does not match what it saved.
# 4: grid[1] is a block-max over each 8x8 fine block, and entity_flags is saved.
OBS_VERSION = 4


def _resize_map(array: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbor map resize without a PIL dependency."""
    h, w = array.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)
    yi = (np.arange(size) * h / size).astype(np.int64).clip(0, h - 1)
    xi = (np.arange(size) * w / size).astype(np.int64).clip(0, w - 1)
    return array[yi][:, xi].astype(np.float32, copy=False)


def _resize_map_max(array: np.ndarray, size: int) -> np.ndarray:
    """Block-max map resize: a coarse cell is known if ANY fine cell is known.

    Nearest-neighbour picks one fine cell per 8x8 block, so a single known
    pixel lands on the coarse grid with probability 1/64 -- which is why 90.8%
    of visible enemy entity rows sat on coarse cells whose known channel read 0.
    """
    h, w = array.shape
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.float32)
    yi = (np.arange(size) * h / size).astype(np.int64).clip(0, h - 1)
    xi = (np.arange(size) * w / size).astype(np.int64).clip(0, w - 1)
    block = np.maximum.reduceat(array.astype(np.float32, copy=False), yi, axis=0)
    block = np.maximum.reduceat(block, xi, axis=1)
    return block


class CommanderObservationEncoder:
    """Encode a filtered Native snapshot into policy-ready arrays."""

    def __init__(self, config: CommanderObsConfig = CommanderObsConfig(),
                 type_ids: Optional[Mapping[int, int]] = None) -> None:
        self.cfg = config
        self.type_ids = {int(k): int(v) for k, v in (type_ids or {}).items()}

    def encode(self, snapshot: dict,
               map_grid: Optional[dict] = None,
               type_kinds: Optional[Mapping[int, int]] = None,
               own_house: Optional[int] = None) -> dict[str, np.ndarray]:
        cfg = self.cfg
        objects = np.asarray(snapshot.get("objects"), dtype=np.uint32)
        houses = np.asarray(snapshot.get("houses"), dtype=np.uint32)
        n = min(len(objects), cfg.max_entities)
        entities = np.zeros((cfg.max_entities, ENTITY_DIM), dtype=np.float32)
        entity_mask = np.zeros((cfg.max_entities,), dtype=bool)
        entity_flags = np.zeros((cfg.max_entities,), dtype=np.int32)
        kinds = {int(k): int(v) for k, v in (type_kinds or {}).items()}
        if own_house is None:
            cp = np.nonzero(houses[:, 4] & 2)[0] if houses.size else []
            own_house = int(houses[int(cp[0]), 0]) if len(cp) else 0

        map_w = max(1, int(snapshot.get("map_width", 0) or
                           (map_grid or {}).get("width", 1)))
        map_h = max(1, int(snapshot.get("map_height", 0) or
                           (map_grid or {}).get("height", 1)))
        own_units = own_buildings = enemy_visible = 0
        for i, row in enumerate(objects[:n]):
            ptr = int(row[0])
            if ptr == 0 or not (int(row[6]) & 1):
                continue
            owner = int(row[2])
            type_ptr = int(row[1])
            kind = int(kinds.get(type_ptr, QueueKind.ANY))
            entity_mask[i] = True
            entity_flags[i] = int(row[6])
            entities[i] = (
                1.0,
                1.0 if owner == own_house else 0.0,
                min(float(row[3]) / (map_w * 256.0), 1.0),
                min(float(row[4]) / (map_h * 256.0), 1.0),
                min(float(row[5]) / 1000.0, 1.0),
                min(float(self.type_ids.get(type_ptr, 0)) /
                    max(1, cfg.max_type_id), 1.0),
                min(float(kind) / 5.0, 1.0),
                min(float(row[10]) / 32.0, 1.0),
                min(float(row[7]) / (map_w * 256.0), 1.0),
                min(float(row[8]) / (map_h * 256.0), 1.0),
            )
            if owner == own_house:
                if kind == int(QueueKind.BUILDING):
                    own_buildings += 1
                elif not (int(row[6]) & 2):
                    own_units += 1
            else:
                enemy_visible += 1

        # Spatial channels: passable, known, ore (log-scaled), occupancy.
        grid = np.zeros((GRID_CHANNELS, cfg.grid_size, cfg.grid_size),
                        dtype=np.float32)
        if map_grid is not None:
            h = int(map_grid["height"])
            w = int(map_grid["width"])
            passable = passable_mask(map_grid)
            known = np.asarray(map_grid.get("known",
                                            np.ones((h, w), bool)),
                               dtype=bool)
            ore = np.asarray(map_grid.get("tiberium_value",
                                          np.zeros((h, w), np.float32)),
                             dtype=np.float32)
            grid[0] = _resize_map(passable, cfg.grid_size)
            grid[1] = _resize_map_max(known, cfg.grid_size)
            ore_norm = np.arcsinh(np.maximum(ore, 0.0) / 100.0)
            grid[2] = _resize_map(ore_norm, cfg.grid_size)
            for i in np.nonzero(entity_mask)[0]:
                x = int(entities[i, 2] * (cfg.grid_size - 1))
                y = int(entities[i, 3] * (cfg.grid_size - 1))
                grid[3, y, x] = 1.0 if entities[i, 1] > 0.5 else -1.0

        money = 0.0
        power = 0.0
        if houses.size:
            cp = np.nonzero(houses[:, 4] & 2)[0]
            if len(cp):
                row = int(cp[0])
                money = float(houses[row, 1])
                if "power_ratio" in snapshot:
                    power = float(np.asarray(snapshot["power_ratio"])[row])
        # Block-max grid[1] raises this mean, so global[5] is not comparable
        # across OBS_VERSION 3 and 4 corpora.
        known_frac = float(grid[1].mean()) if map_grid is not None else 0.0
        global_vec = np.zeros((cfg.global_dim,), dtype=np.float32)
        values = [
            float(snapshot.get("frame", 0)) / 100000.0,
            money / 100000.0,
            own_units / 20.0,
            own_buildings / 20.0,
            enemy_visible / 20.0,
            known_frac,
            map_w / 512.0,
            map_h / 512.0,
            power,
            float(snapshot.get("stage", 0)) / 3.0,
            float(snapshot.get("restart_seq", 0)) / 100.0,
            float(snapshot.get("terminal_seq", 0)) / 100.0,
        ]
        global_vec[:min(len(values), cfg.global_dim)] = values[:cfg.global_dim]
        return {
            "entities": entities,
            "entity_mask": entity_mask,
            "entity_flags": entity_flags,
            "grid": grid,
            "global": global_vec,
        }
