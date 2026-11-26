"""Observation encoder: pyra2yr game state -> fixed-shape tensors for a CNN.

The agent sees the battlefield as a multi-channel grid plus a small global
feature vector:

  grid channels (C=9), shape (9, G, G) with G=_GRID (default 64):
    0 my mobile units            (count per cell, capped)
    1 enemy mobile units
    2 my buildings
    3 enemy buildings
    4 my units health (mean, normalized)
    5 enemy units health (mean, normalized)
    6 my military value (type-weight sum, normalized)
    7 enemy military value
    8 fog/unknown placeholder (all ones where we have no info = 0 for now)

  global features (10):
    money, power_output, power_drain, my_units, enemy_units,
    my_buildings, enemy_buildings, frame/1e5, defeated flag, ratio of forces

RA2 map coordinates are in leptons: 1 cell == 256 leptons.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from .ra2_types import COUNTRIES, is_building

_GRID = 64
_CELL = 256.0
_GRID_CHANNELS = 9

# rough "military value" per object type keyword (used for channel 6/7)
_VALUE_HINTS = {
    "mcv": 8.0, "harvester": 6.0, "refinery": 10.0, "conyard": 12.0,
    "war factory": 10.0, "barracks": 6.0, "power": 5.0, "radar": 6.0,
    "lab": 8.0, "tank": 5.0, "grizzly": 5.0, "rhino": 6.0, "apocalypse": 9.0,
    "flak": 3.0, "tesla": 4.0, "prism": 5.0, "sniper": 3.0, "engineer": 2.0,
    "dog": 1.0, "gi": 2.0, "conscript": 2.0, "v3": 5.0, "kirov": 7.0,
}


def _cell_of(x: float, y: float) -> Tuple[int, int]:
    return int(x // _CELL), int(y // _CELL)


def _value_of(name: str) -> float:
    low = name.lower()
    for k, v in _VALUE_HINTS.items():
        if k in low:
            return v
    return 2.0


def _grid_from_cells(cells: list[Tuple[int, int]], map_cells: int) -> np.ndarray:
    """Paint cell coordinates onto a GxG grid (map_cells = map size in cells)."""
    g = np.zeros((_GRID, _GRID), dtype=np.float32)
    if map_cells <= 0 or not cells:
        return g
    scale = _GRID / float(map_cells)
    arr = np.asarray(cells, dtype=np.float64)
    gx = np.trunc(arr[:, 0] * scale).astype(np.int64)
    gy = np.trunc(arr[:, 1] * scale).astype(np.int64)
    ok = (gx >= 0) & (gx < _GRID) & (gy >= 0) & (gy < _GRID)
    np.add.at(g, (gy[ok], gx[ok]), 1.0)
    return np.clip(g, 0.0, 5.0) / 5.0


def _paint_health_grid(cells, healths, map_cells: int,
                       grid_size: int) -> np.ndarray:
    g = np.zeros((grid_size, grid_size), dtype=np.float32)
    if not cells or map_cells <= 0:
        return g
    scale = grid_size / float(map_cells)
    arr = np.asarray(cells, dtype=np.float64)
    hp = np.asarray(healths, dtype=np.float32)
    gx = np.trunc(arr[:, 0] * scale).astype(np.int64)
    gy = np.trunc(arr[:, 1] * scale).astype(np.int64)
    ok = (gx >= 0) & (gx < grid_size) & (gy >= 0) & (gy < grid_size)
    np.maximum.at(g, (gy[ok], gx[ok]), hp[ok])
    return g


class ObservationEncoder:
    """Turns pyra2yr state objects into (grid, global) numpy arrays."""

    def __init__(self, grid: int = _GRID) -> None:
        self.grid = grid
        self.map_cells = 128          # updated from map data when available

    def set_map_size(self, cells: int) -> None:
        if cells > 0:
            self.map_cells = cells

    def encode(self, state: Any) -> Tuple[np.ndarray, np.ndarray]:
        me = next((h for h in state.houses if h.current_player), None)
        if me is None:
            return (np.zeros((_GRID_CHANNELS, self.grid, self.grid), dtype=np.float32),
                    np.zeros((10,), dtype=np.float32))

        my_units, en_units = [], []
        my_bld, en_bld = [], []
        my_uhp, en_uhp = [], []
        my_val = en_val = 0.0

        for o in state.objects:
            if not o.on_map:
                continue
            cell = _cell_of(o.coordinates.x, o.coordinates.y)
            mine = (o.pointer_house == me.self)
            # Structures by the engine's abstract type; the stationary/HP guess
            # only stays as a fallback for snapshots without the type bit.
            bld = is_building(o) or (o.destination.x == 0
                                     and o.destination.y == 0
                                     and o.health >= 400)
            hp = float(o.health) / 400.0
            val = 2.0   # default weight (we don't parse type names here)
            if mine:
                (my_bld if bld else my_units).append(cell)
                if not bld:
                    my_uhp.append(min(hp, 1.0))
                    my_val += val
            else:
                (en_bld if bld else en_units).append(cell)
                if not bld:
                    en_uhp.append(min(hp, 1.0))
                    en_val += val

        grid = np.zeros((_GRID_CHANNELS, self.grid, self.grid), dtype=np.float32)
        grid[0] = self._paint(my_units)
        grid[1] = self._paint(en_units)
        grid[2] = self._paint(my_bld)
        grid[3] = self._paint(en_bld)
        grid[4] = self._paint_health(my_units, my_uhp)
        grid[5] = self._paint_health(en_units, en_uhp)
        grid[6] = grid[0] * min(1.0, my_val / 50.0)
        grid[7] = grid[1] * min(1.0, en_val / 50.0)
        grid[8] = 0.0

        glob = np.array([
            float(me.money) / 10000.0,
            float(me.power_output) / 2000.0,
            float(me.power_drain) / 2000.0,
            len(my_units) / 50.0,
            len(en_units) / 50.0,
            len(my_bld) / 30.0,
            len(en_bld) / 30.0,
            float(state.current_frame) / 100000.0,
            1.0 if me.defeated else 0.0,
            (my_val + 1.0) / (en_val + 1.0) / 10.0,
        ], dtype=np.float32)
        # Country one-hot (see docs/factions.md): lets one policy learn the
        # country-specific build orders and exclusive units.
        country_vec = np.zeros(len(COUNTRIES), dtype=np.float32)
        for idx, name in COUNTRIES.items():
            if name == me.faction:
                country_vec[idx] = 1.0
                break
        return grid, np.concatenate([glob, country_vec])

    def _paint(self, cells: list[Tuple[int, int]]) -> np.ndarray:
        return _grid_from_cells(cells, self.map_cells)

    def _paint_health(self, cells, healths) -> np.ndarray:
        return _paint_health_grid(cells, healths, self.map_cells, self.grid)


def encode_fast(snap, map_cells: int = 128):
    """Fast-bridge path: build (grid, global) straight from the binary
    snapshot.  Bit-identical to ObservationEncoder.encode for the same
    underlying state (verified by tests/_fastbridge_test)."""
    hs = snap["houses"]
    objs = snap["objects"]
    fcs = snap["factions"]
    grid = np.zeros((_GRID_CHANNELS, _GRID, _GRID), dtype=np.float32)
    n_glob = 10 + len(COUNTRIES)
    cp = np.nonzero(hs[:, 4] & 2)[0] if len(hs) else np.array([], dtype=int)
    if len(cp) == 0:
        return grid, np.zeros((n_glob,), dtype=np.float32)
    me = int(cp[0])
    me_self = int(hs[me, 0])
    money = int(hs[me, 1].astype(np.int32))
    pout = int(hs[me, 2].astype(np.int32))
    pdrain = int(hs[me, 3].astype(np.int32))
    defeated = 1.0 if (int(hs[me, 4]) & 1) else 0.0

    my_cells, en_cells, my_bc, en_bc = [], [], [], []
    my_uhp, en_uhp = [], []
    if len(objs):
        on_map = (objs[:, 6] & 1).astype(bool)
        building_bit = (objs[:, 6] & (1 << 9)).astype(bool)
        house = objs[:, 2]
        hp = objs[:, 5].astype(np.int32)
        x = objs[:, 3].astype(np.int32) // 256
        y = objs[:, 4].astype(np.int32) // 256
        dx = objs[:, 7].astype(np.int32)
        dy = objs[:, 8].astype(np.int32)
        mine = on_map & (house == me_self)
        is_bld = building_bit | ((dx == 0) & (dy == 0) & (hp >= 400))
        my_u = mine & ~is_bld
        en_u = on_map & ~mine & ~is_bld
        my_b = mine & is_bld
        en_b = on_map & ~mine & is_bld
        my_cells = list(zip(x[my_u].tolist(), y[my_u].tolist()))
        en_cells = list(zip(x[en_u].tolist(), y[en_u].tolist()))
        my_bc = list(zip(x[my_b].tolist(), y[my_b].tolist()))
        en_bc = list(zip(x[en_b].tolist(), y[en_b].tolist()))
        my_uhp = [min(float(h) / 400.0, 1.0) for h in hp[my_u].tolist()]
        en_uhp = [min(float(h) / 400.0, 1.0) for h in hp[en_u].tolist()]

    my_val = 2.0 * len(my_cells)
    en_val = 2.0 * len(en_cells)
    grid[0] = _grid_from_cells(my_cells, map_cells)
    grid[1] = _grid_from_cells(en_cells, map_cells)
    grid[2] = _grid_from_cells(my_bc, map_cells)
    grid[3] = _grid_from_cells(en_bc, map_cells)
    grid[4] = _paint_health_grid(my_cells, my_uhp, map_cells, _GRID)
    grid[5] = _paint_health_grid(en_cells, en_uhp, map_cells, _GRID)
    grid[6] = grid[0] * min(1.0, my_val / 50.0)
    grid[7] = grid[1] * min(1.0, en_val / 50.0)
    grid[8] = 0.0

    glob = np.array([
        money / 10000.0,
        pout / 2000.0,
        pdrain / 2000.0,
        len(my_cells) / 50.0,
        len(en_cells) / 50.0,
        len(my_bc) / 30.0,
        len(en_bc) / 30.0,
        float(snap["frame"]) / 100000.0,
        defeated,
        (my_val + 1.0) / (en_val + 1.0) / 10.0,
    ], dtype=np.float32)
    country_vec = np.zeros(len(COUNTRIES), dtype=np.float32)
    for idx, name in COUNTRIES.items():
        if name == fcs[me]:
            country_vec[idx] = 1.0
            break
    return grid, np.concatenate([glob, country_vec])


GRID_CHANNELS = _GRID_CHANNELS
GRID_SIZE = _GRID
GLOBAL_DIM = 10 + len(COUNTRIES)      # base features + country one-hot
