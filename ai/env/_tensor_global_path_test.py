"""Check the opt-in global A* route driver in Tensor Core."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (MOVE, TensorCore, TensorCoreConfig,
                             load_type_specs)


def main() -> int:
    specs = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    names = [s.name for s in specs]
    gi = names.index("infantry")
    cfg = TensorCoreConfig(
        batch_size=1, max_entities=32, players=2,
        map_width=32, map_height=20, grid=32,
        max_steps=200, device="cpu", use_global_path=True,
    )
    core = TensorCore(cfg, seed=2, type_specs=specs)
    s = core.state
    s.type_id.fill_(-1)
    s.owner.fill_(-1)
    s.hp.zero_()
    s.max_hp.zero_()
    s.x.zero_()
    s.y.zero_()
    s.dest_x.zero_()
    s.dest_y.zero_()
    s.path_x.zero_()
    s.path_y.zero_()
    s.target.fill_(-1)
    s.cooldown.zero_()
    s.burst_left.zero_()
    s.burst_timer.zero_()
    s.burst_index.zero_()
    s.mission.zero_()
    s.alive.zero_()
    s.proj_alive.zero_()
    s.proj_owner.fill_(-1)
    s.proj_type.fill_(-1)
    s.proj_target.fill_(-1)
    s.proj_timer.zero_()
    s.passable.fill_(True)
    # A vertical wall forces a route around it.
    s.passable[0, 4:17, 12] = False
    s.type_id[0, 0] = gi
    s.owner[0, 0] = 0
    s.hp[0, 0] = s.max_hp[0, 0] = 125.0
    s.x[0, 0] = 2.0
    s.y[0, 0] = 10.0
    s.alive[0, 0] = True

    act = torch.zeros((1, 32), dtype=torch.long)
    move = torch.zeros((1, 32, 2), dtype=torch.float32)
    target = torch.full((1, 32), -1, dtype=torch.long)
    build = torch.full((1, 2), -1, dtype=torch.long)
    act[0, 0] = MOVE
    move[0, 0] = torch.tensor([20.0, 10.0])
    core.step(act, move, target, build)
    for step in range(180):
        core.step(torch.zeros_like(act), move, target, build)
        if float(s.x[0, 0]) >= 19.0:
            break

    assert float(s.x[0, 0]) >= 19.0, float(s.x[0, 0])
    print("TENSOR_GLOBAL_PATH_OK", float(s.x[0, 0]), float(s.y[0, 0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

