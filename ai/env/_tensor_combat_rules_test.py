"""Verify that Tensor Core applies real Warhead Verses by target armor."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (ATTACK, ATTACK_MISSION, TensorCore,  # noqa: E402
                             TensorCoreConfig, load_type_specs)


def run_duel(core: TensorCore, shooter_type: int, target_type: int,
             target_hp: float):
    s = core.state
    s.type_id.zero_()
    s.owner.fill_(-1)
    s.alive.zero_()
    s.hp.zero_()
    s.max_hp.zero_()
    s.x.zero_()
    s.y.zero_()
    s.dest_x.zero_()
    s.dest_y.zero_()
    s.target.fill_(-1)
    s.cooldown.zero_()
    s.mission.zero_()
    s.step.zero_()
    s.done.zero_()
    s.winner.fill_(-1)

    s.type_id[0, 0] = shooter_type
    s.owner[0, 0] = 0
    s.hp[0, 0] = s.max_hp[0, 0] = 500.0
    s.x[0, 0], s.y[0, 0] = 10.0, 10.0
    s.alive[0, 0] = True
    s.mission[0, 0] = ATTACK_MISSION
    s.target[0, 0] = 1

    s.type_id[0, 1] = target_type
    s.owner[0, 1] = 1
    s.hp[0, 1] = s.max_hp[0, 1] = target_hp
    s.x[0, 1], s.y[0, 1] = 12.0, 10.0
    s.alive[0, 1] = True

    act = torch.zeros_like(s.type_id)
    act[0, 0] = ATTACK
    move = torch.zeros((1, s.type_id.shape[1], 2), device=core.device)
    target = torch.full_like(s.type_id, -1)
    target[0, 0] = 1
    build = torch.full((1, core.cfg.players), -1, dtype=torch.long,
                       device=core.device)
    initial_hp = s.hp[0, 1].item()
    for _ in range(8):
        core.step(act, move, target, build)
        if abs(s.hp[0, 1].item() - initial_hp) > 1e-6:
            break
    return s.hp[0, 1].item()


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    specs = load_type_specs(AI / "env" / "tensor_rules.playable.manifest.json")
    names = [s.name for s in specs]
    gi = names.index("infantry")
    tank = names.index("tank")

    cfg = TensorCoreConfig(batch_size=1, max_entities=16, grid=64,
                           device=dev)
    core = TensorCore(cfg, seed=3, type_specs=specs)
    assert core.types.verses.shape == (len(specs), 11)
    assert core.types.armor_id[gi].item() == 0   # none
    assert core.types.armor_id[tank].item() == 5  # heavy

    # M60 + SA: 15 damage * 25% versus heavy armor = 3 after truncation.
    hp_after = run_duel(core, gi, tank, 300.0)
    assert abs(hp_after - (300.0 - 3.0)) < 1e-4, hp_after

    # 105mm + AP: 65 damage * 25% versus none armor = 16 after truncation.
    hp_after = run_duel(core, tank, gi, 125.0)
    assert abs(hp_after - (125.0 - 16.0)) < 1e-4, hp_after
    print("TENSOR_COMBAT_RULES_OK", dev,
          "gi_heavy_hp", 297.0,
          "tank_none_hp", 109.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
