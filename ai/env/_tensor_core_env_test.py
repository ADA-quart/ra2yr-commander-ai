"""End-to-end batch-env check for the ML-native Tensor Core adapter."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (N_GLOBAL_OBS, TensorCoreConfig,  # noqa: E402
                             load_type_specs)
from env.tensor_core_env import TensorCoreBatchEnv  # noqa: E402


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = TensorCoreConfig(batch_size=32, max_entities=128, grid=64,
                           map_width=80, map_height=48,
                           max_steps=20, device=dev)
    specs = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    env = TensorCoreBatchEnv(cfg, seed=11, type_specs=specs)
    barrier = torch.ones((cfg.map_height, cfg.map_width), dtype=torch.bool)
    barrier[:, cfg.map_width // 2] = False
    env.core.set_passable(barrier)
    grid, glob = env.reset()
    assert tuple(grid.shape) == (32, 9, 64, 64)
    assert tuple(glob.shape) == (32, N_GLOBAL_OBS)
    resets = 0
    for _ in range(60):
        act, move, target, build = env.core.random_actions()
        (grid, glob), reward, terminal, info = env.step(
            act, move, target, build)
        assert grid.shape == (32, 9, 64, 64)
        assert glob.shape == (32, N_GLOBAL_OBS)
        assert torch.isfinite(reward).all()
        resets += int(terminal.sum())
    assert resets > 0
    assert not bool(env.state.passable[:, :, cfg.map_width // 2].any()), \
        "row reset discarded the static passability template"
    print("TENSOR_CORE_ENV_OK", dev, "resets", resets,
          "step_max", int(env.state.step.max()),
          "alive", int(env.state.alive.sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
