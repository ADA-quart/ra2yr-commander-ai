"""Equivalence test: old (loop) vs new (vectorised) grid painters."""
import sys

import numpy as np

sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.observation import ObservationEncoder, _GRID, _grid_from_cells


def old_grid(cells, map_cells):
    g = np.zeros((_GRID, _GRID), dtype=np.float32)
    if map_cells <= 0:
        return g
    scale = _GRID / float(map_cells)
    for (cx, cy) in cells:
        gx = int(cx * scale)
        gy = int(cy * scale)
        if 0 <= gx < _GRID and 0 <= gy < _GRID:
            g[gy, gx] += 1.0
    return np.clip(g, 0.0, 5.0) / 5.0


def old_health(cells, healths, map_cells, grid=64):
    g = np.zeros((grid, grid), dtype=np.float32)
    if not cells or map_cells <= 0:
        return g
    scale = grid / float(map_cells)
    for (cx, cy), hp in zip(cells, healths):
        gx, gy = int(cx * scale), int(cy * scale)
        if 0 <= gx < grid and 0 <= gy < grid:
            g[gy, gx] = max(g[gy, gx], float(hp))
    return g


rng = np.random.default_rng(0)
enc = ObservationEncoder()
for trial in range(400):
    n = int(rng.integers(0, 400))
    map_cells = int(rng.integers(1, 500))
    cells = [(float(rng.integers(0, 500)), float(rng.integers(0, 500)))
             for _ in range(n)]
    a = old_grid(cells, map_cells)
    b = _grid_from_cells(cells, map_cells)
    assert np.array_equal(a, b), ("grid", trial)
    enc.map_cells = map_cells
    hps = [float(rng.random()) for _ in range(n)]
    a = old_health(cells, hps, map_cells)
    b = enc._paint_health(cells, hps)
    assert np.array_equal(a, b), ("health", trial)
print("equivalence ok (400 random trials, grid+health)")
