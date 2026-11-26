"""Check the Tensor Core ore/harvester/refinery loop."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (HARVEST, IDLE, RETURN_MISSION,
                             TensorCore, TensorCoreConfig, load_type_specs)


def main() -> int:
    specs = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    names = [s.name for s in specs]
    miner = names.index("miner")
    refinery = names.index("refinery")
    cfg = TensorCoreConfig(
        batch_size=1, max_entities=32, players=2,
        map_width=24, map_height=16, grid=16,
        max_steps=300, device="cpu",
    )
    core = TensorCore(cfg, seed=7, type_specs=specs)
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
    s.cargo.zero_()
    s.proj_alive.zero_()
    s.proj_owner.fill_(-1)
    s.proj_type.fill_(-1)
    s.proj_target.fill_(-1)
    s.proj_timer.zero_()
    s.passable.fill_(True)
    ore = torch.zeros((16, 24), dtype=torch.float32)
    ore[8, 10] = 20.0
    core.set_ore(ore)
    s.type_id[0, 0] = miner
    s.owner[0, 0] = 0
    s.hp[0, 0] = s.max_hp[0, 0] = 1000.0
    s.x[0, 0], s.y[0, 0] = 2.0, 8.0
    s.alive[0, 0] = True
    s.type_id[0, 1] = refinery
    s.owner[0, 1] = 0
    s.hp[0, 1] = s.max_hp[0, 1] = 1000.0
    s.x[0, 1], s.y[0, 1] = 18.0, 8.0
    s.alive[0, 1] = True
    start_money = float(s.money[0, 0])

    act = torch.zeros((1, 32), dtype=torch.long)
    move = torch.zeros((1, 32, 2), dtype=torch.float32)
    target = torch.full((1, 32), -1, dtype=torch.long)
    build = torch.full((1, 2), -1, dtype=torch.long)
    act[0, 0] = HARVEST
    core.step(act, move, target, build)
    assert int(s.mission[0, 0]) != IDLE

    for _ in range(200):
        core.step(torch.zeros_like(act), move, target, build)
        if float(s.cargo[0, 0]) >= 20.0:
            break
    assert float(s.cargo[0, 0]) == 20.0, float(s.cargo[0, 0])
    assert int(s.mission[0, 0]) == RETURN_MISSION
    for _ in range(200):
        core.step(torch.zeros_like(act), move, target, build)
        if float(s.cargo[0, 0]) == 0.0:
            break
    assert float(s.cargo[0, 0]) == 0.0
    assert float(s.money[0, 0]) > start_money, (
        start_money, float(s.money[0, 0]))
    print("TENSOR_ECONOMY_OK", start_money, float(s.money[0, 0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

