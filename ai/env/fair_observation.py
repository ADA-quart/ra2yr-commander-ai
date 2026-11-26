"""Fail-closed observation filtering for a fair LAN opponent.

FastState contains the full game graph because the bridge is also used by
offline oracles and the native simulator.  A policy must not consume that
graph directly.  This module builds the policy view: own entities are always
available, enemy entities only when the Native snapshot marks them discovered,
and map cells only when the Native visibility mask says they are known.

The caller owns the map visibility mask.  If it is absent, the filter keeps
only cells occupied by own objects; it never falls back to "show everything".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .faststate import OBJECT_FLAGS


ON_MAP = int(OBJECT_FLAGS["on_map"])
DISCOVERED = int(OBJECT_FLAGS["discovered"])


@dataclass
class FairObservation:
    """Filtered arrays ready for the commander encoder."""

    snapshot: dict
    map_grid: Optional[dict]
    own_house: int
    visible_objects: np.ndarray
    known_cells: np.ndarray
    visible_house_mask: np.ndarray


def _current_player_house(houses: np.ndarray) -> int:
    if houses.size == 0:
        return 0
    rows = np.nonzero(houses[:, 4] & 2)[0]
    return int(houses[int(rows[0]), 0]) if rows.size else 0


class FairObservationView:
    """Build the only observation a deployed policy is allowed to consume."""

    def __init__(self, fail_closed: bool = True,
                 own_visibility_radius: int = 2) -> None:
        self.fail_closed = bool(fail_closed)
        self.own_visibility_radius = max(0, int(own_visibility_radius))

    def filter(self, snapshot: dict,
               map_grid: Optional[dict] = None,
               known_cells: Optional[np.ndarray] = None) -> FairObservation:
        objects = np.asarray(snapshot.get("objects"), dtype=np.uint32)
        houses = np.asarray(snapshot.get("houses"), dtype=np.uint32)
        own_house = _current_player_house(houses)

        visible = np.zeros(len(objects), dtype=bool)
        for i, row in enumerate(objects):
            ptr = int(row[0])
            flags = int(row[6])
            owner = int(row[2])
            if ptr == 0 or not (flags & ON_MAP):
                continue
            if owner == own_house:
                visible[i] = True
            elif not self.fail_closed:
                visible[i] = True
            else:
                visible[i] = bool(flags & DISCOVERED)

        out = dict(snapshot)
        out["objects"] = objects.copy()
        out["objects"][~visible, :] = 0

        # Enemy houses and factories are not valid policy inputs unless the
        # corresponding object was discovered.  Keep own rows and the current
        # player marker; hidden rows become zeroed placeholders so array
        # indices and target slots remain stable.
        visible_houses = np.zeros(len(houses), dtype=bool)
        for i, row in enumerate(houses):
            ptr = int(row[0])
            if ptr == own_house or (row[4] & 2):
                visible_houses[i] = True
            elif not self.fail_closed:
                visible_houses[i] = True
        out["houses"] = houses.copy()
        out["houses"][~visible_houses, :] = 0

        factories = np.asarray(snapshot.get("factories"), dtype=np.uint32)
        if factories.size:
            visible_factories = np.isin(factories[:, 0], houses[visible_houses, 0])
            factories = factories.copy()
            factories[~visible_factories, :] = 0
            out["factories"] = factories

        out_grid = None
        if map_grid is not None:
            out_grid = dict(map_grid)
            grid_h = int(map_grid["height"])
            grid_w = int(map_grid["width"])
            if known_cells is None and "known" in map_grid:
                known = np.asarray(map_grid["known"], dtype=bool)
                if known.shape != (grid_h, grid_w):
                    raise ValueError("native known-cell mask shape mismatch")
            elif known_cells is None:
                known = np.zeros((grid_h, grid_w), dtype=bool)
                for i in np.nonzero(visible)[0]:
                    x = int(objects[i, 3]) // 256
                    y = int(objects[i, 4]) // 256
                    if 0 <= x < grid_w and 0 <= y < grid_h:
                        known[y, x] = True
            else:
                known = np.asarray(known_cells, dtype=bool)
                if known.shape != (grid_h, grid_w):
                    raise ValueError("known_cells shape does not match map")
            # The native shroud field is display-oriented and can be stale
            # or inactive for a computer-controlled player.  Own units always
            # reveal their immediate neighborhood, so union that conservative
            # local footprint into the map mask.
            for i in np.nonzero(visible)[0]:
                if int(objects[i, 2]) != own_house:
                    continue
                x = int(objects[i, 3]) // 256
                y = int(objects[i, 4]) // 256
                r = self.own_visibility_radius
                x0, x1 = max(0, x - r), min(grid_w, x + r + 1)
                y0, y1 = max(0, y - r), min(grid_h, y + r + 1)
                known[y0:y1, x0:x1] = True
            out_grid["known"] = known.copy()
        return FairObservation(
            snapshot=out,
            map_grid=out_grid,
            own_house=own_house,
            visible_objects=visible,
            known_cells=(out_grid["known"] if out_grid is not None
                         else np.zeros((0, 0), dtype=bool)),
            visible_house_mask=visible_houses,
        )

    def assert_fair(self, obs: FairObservation) -> None:
        """Small invariant check used by tests and pre-training audits."""
        objects = obs.snapshot["objects"]
        own = obs.own_house
        for row in objects:
            ptr = int(row[0])
            owner = int(row[2])
            if ptr and owner and owner != own and not (int(row[6]) & DISCOVERED):
                raise AssertionError("hidden enemy object leaked into policy")
        if obs.map_grid is not None and "known" in obs.map_grid:
            if obs.map_grid["known"].shape != (
                    int(obs.map_grid["height"]), int(obs.map_grid["width"])):
                raise AssertionError("known-cell mask has wrong shape")
