"""Check native FastState -> Tensor Core state conversion (offline)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (N_GLOBAL_OBS, TensorCore,  # noqa: E402
                             TensorCoreConfig, TypeTable, load_type_specs)
from env.tensor_parity import compare_snapshot  # noqa: E402
from env.tensor_snapshot import snapshot_to_state, snapshots_to_batch  # noqa: E402


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hs = np.zeros((2, 16), dtype=np.uint32)
    hs[0, 0] = 1001
    hs[0, 1] = 1234
    hs[0, 4] = 2  # current player
    hs[1, 0] = 1002
    hs[1, 1] = 5678
    objs = np.zeros((4, 16), dtype=np.uint32)
    rows = [
        (11, 100, 1001, 10 * 256, 10 * 256, 100, 1),
        (12, 200, 1001, 12 * 256, 10 * 256, 400, 1),
        (13, 200, 1002, 50 * 256, 50 * 256, 400, 1),
        (14, 300, 1002, 54 * 256, 54 * 256, 1000, 1),
    ]
    for i, (selfp, typ, house, x, y, hp, flags) in enumerate(rows):
        objs[i, 0], objs[i, 1], objs[i, 2] = selfp, typ, house
        objs[i, 3], objs[i, 4], objs[i, 5], objs[i, 6] = x, y, hp, flags
    objs[1, 10] = 10  # Mission_Harvest
    facs = np.zeros((1, 8), dtype=np.uint32)
    facs[0, :5] = [1001, 0, 20, 0, 200]
    snap = {"houses": hs, "objects": objs, "frame": 42,
            "map_size": (96, 128),
            "power_ratio": np.asarray([0.75, 1.0], dtype=np.float32),
            "cargo": np.asarray([0, 30, 0, 0], dtype=np.float32),
            "factories": facs,
            "factory_queue": facs[:, 4:8]}
    specs = load_type_specs(AI / "env" / "tensor_rules.json")
    types = TypeTable(torch.device(dev), specs)
    state = snapshot_to_state(
        snap, {100: 0, 200: 1, 300: 2}, {1001: 0, 1002: 1},
        types, max_entities=32, device=dev,
    )
    assert state.type_id.shape == (1, 32)
    assert int(state.alive.sum()) == 4
    assert int(state.money[0, 0]) == 1234
    assert int(state.money[0, 1]) == 5678
    assert abs(float(state.power_ratio[0, 0]) - 0.75) < 1e-6
    assert abs(float(state.cargo[0, 1]) - 30.0) < 1e-6
    assert int(state.mission[0, 1]) == 3
    assert int(state.prod_type[0, 0]) == 1
    assert abs(float(state.prod_timer[0, 0]) - 34.0) < 1e-6
    assert abs(float(state.x[0, 0]) - 10.0) < 1e-5
    assert state.passable.shape == (1, 128, 96)
    cfg = TensorCoreConfig(batch_size=1, max_entities=32, grid=64,
                           map_width=96, map_height=128,
                           device=dev)
    core = TensorCore(cfg)
    core.state = state
    grid, glob = core.observe()
    assert tuple(grid.shape) == (1, 9, 64, 64)
    assert tuple(glob.shape) == (1, N_GLOBAL_OBS)
    batch = snapshots_to_batch(
        [snap, snap], {100: 0, 200: 1, 300: 2}, {1001: 0, 1002: 1},
        types, max_entities=32, device=dev,
        map_width=96, map_height=128,
    )
    assert batch.type_id.shape == (2, 32)
    parity = compare_snapshot(
        snap, {100: 0, 200: 1, 300: 2}, {1001: 0, 1002: 1},
        types, max_entities=32, device=dev,
        map_width=96, map_height=128, type_specs=specs,
    )
    assert parity.grid_max_abs < 1e-6, parity
    assert parity.glob_max_abs < 1e-6, parity
    print("TENSOR_SNAPSHOT_OK", dev, "alive", int(state.alive.sum()),
          "batch", tuple(batch.type_id.shape),
          "parity", parity.grid_max_abs, parity.glob_max_abs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
