"""Correctness and throughput check for the ML-native Tensor Core prototype."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (N_ENTITY_ACTIONS, N_GLOBAL_OBS,  # noqa: E402
                             TensorCore, TensorCoreConfig, load_type_specs)


def run(batch: int, steps: int, device: str, bench: bool) -> None:
    cfg = TensorCoreConfig(batch_size=batch, max_entities=128, grid=64,
                           map_width=96, map_height=128,
                           max_steps=300, device=device)
    rules_path = AI / "env" / "tensor_rules.playable.manifest.json"
    if not rules_path.exists():
        rules_path = AI / "env" / "tensor_rules.playable.json"
    if not rules_path.exists():
        rules_path = AI / "env" / "tensor_rules.json"
    specs = load_type_specs(rules_path)
    sim = TensorCore(cfg, seed=7, type_specs=specs)
    sim_data = TensorCore(cfg, seed=7, type_specs=specs)
    assert sim_data.types.names[:3] == ["infantry", "tank", "building"]
    assert sim_data.types.verses.shape == (len(specs), 11)
    assert int(sim_data.types.armor_id[0]) == 0
    assert int(sim_data.types.armor_id[1]) == 5
    assert float(sim_data.types.power[2]) == 200.0
    assert int(sim_data.types.factory_ids[5]) > 0
    assert sim.state.type_id.shape == (batch, 128)
    assert sim.state.money.shape == (batch, 2)
    assert sim.state.passable.shape == (batch, 128, 96)
    assert torch.equal(sim.state.power_out,
                       torch.full_like(sim.state.power_out, 200.0))
    assert torch.equal(sim.state.power_drain,
                       torch.zeros_like(sim.state.power_drain))
    assert sim.state.alive.any(), "reset produced no entities"
    if bench:
        for _ in range(10):
            act, move, target, build = sim.random_actions()
            sim.step(act, move, target, build)
        torch.cuda.synchronize() if sim.device.type == "cuda" else None
        t0 = time.perf_counter()
        for _ in range(steps):
            act, move, target, build = sim.random_actions()
            sim.step(act, move, target, build)
        torch.cuda.synchronize() if sim.device.type == "cuda" else None
        dt = time.perf_counter() - t0
        print("TENSOR_CORE_BENCH steps_per_s=%.1f env_steps_per_s=%.1f device=%s"
              % (steps / dt, steps * batch / dt, sim.device))
        return

    for _ in range(20):
        mask = sim.action_mask()
        act, move, target, build = sim.sample_actions(mask)
        chosen = mask.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        assert bool(chosen.all()), "sample_actions returned an illegal action"
        sim.step(act, move, target, build)
    grid, glob = sim.observe()
    mask = sim.action_mask()
    assert grid.shape == (batch, 9, 64, 64)
    assert glob.shape == (batch, N_GLOBAL_OBS)
    assert mask.shape == (batch, 128, N_ENTITY_ACTIONS)
    assert torch.isfinite(grid).all()
    assert torch.isfinite(glob).all()
    assert torch.isfinite(sim.state.hp).all()
    assert int(sim.state.step.min()) >= 20
    print("TENSOR_CORE_OK", sim.device, "grid", tuple(grid.shape),
          "global", tuple(glob.shape), "alive", int(sim.state.alive.sum()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()
    run(args.batch, args.steps, args.device, args.bench)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
