"""Integration checks for projectiles, splash, tech gates, and terrain masks."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.tensor_core import (ATTACK, ATTACK_MISSION, MOVE_MISSION,
                             TensorCore, TensorCoreConfig, load_type_specs)


def clear(core: TensorCore) -> None:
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
    s.proj_x.zero_()
    s.proj_y.zero_()
    s.money.fill_(1000.0)
    s.income.fill_(1.0)
    s.prod_type.fill_(-1)
    s.prod_timer.zero_()
    s.step.zero_()
    s.done.zero_()
    s.winner.fill_(-1)
    s.passable.fill_(True)


def place(core: TensorCore, slot: int, type_id: int, owner: int,
          x: float, y: float, hp: float = 1000.0) -> None:
    s = core.state
    s.type_id[0, slot] = type_id
    s.owner[0, slot] = owner
    s.hp[0, slot] = s.max_hp[0, slot] = hp
    s.x[0, slot] = x
    s.y[0, slot] = y
    s.alive[0, slot] = True


def action(core: TensorCore, slot: int, op: int, target: int = -1):
    s = core.state
    act = torch.zeros_like(s.type_id)
    act[0, slot] = op
    move = torch.zeros((1, s.type_id.shape[1], 2), device=core.device)
    tgt = torch.full_like(s.type_id, -1)
    tgt[0, slot] = target
    build = torch.full((1, core.cfg.players), -1, dtype=torch.long,
                       device=core.device)
    return act, move, tgt, build


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    specs = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    names = [s.name for s in specs]
    gi = names.index("infantry")
    tank = names.index("tank")
    barracks = names.index("barracks")
    apoc = names.index("apoc")
    cfg = TensorCoreConfig(batch_size=1, max_entities=32, grid=32,
                           map_width=40, map_height=24,
                           max_steps=100, device=dev)
    core = TensorCore(cfg, seed=4, type_specs=specs)

    # Projectile travel: the M60 shot is not applied on the launch step.
    clear(core)
    place(core, 0, tank, 0, 8.0, 10.0)
    place(core, 1, tank, 1, 10.0, 10.0, 300.0)
    core.state.mission[0, 0] = ATTACK_MISSION
    core.state.target[0, 0] = 1
    act, move, tgt, build = action(core, 0, ATTACK, 1)
    core.step(act, move, tgt, build)
    assert core.state.hp[0, 1].item() == 300.0
    for _ in range(5):
        core.step(act, move, tgt, build)
        if core.state.hp[0, 1].item() < 300.0:
            break
    assert core.state.hp[0, 1].item() == 235.0, core.state.hp[0, 1]

    # Splash: one AP shell hits the primary target fully and a nearby target
    # with the CellSpread/PercentAtMax falloff.
    clear(core)
    place(core, 0, tank, 0, 8.0, 10.0)
    place(core, 1, tank, 1, 10.0, 10.0, 300.0)
    place(core, 2, tank, 1, 10.2, 10.0, 300.0)
    core.state.mission[0, 0] = ATTACK_MISSION
    core.state.target[0, 0] = 1
    act, move, tgt, build = action(core, 0, ATTACK, 1)
    for _ in range(8):
        core.step(act, move, tgt, build)
        if core.state.hp[0, 2].item() < 300.0:
            break
    assert core.state.hp[0, 1].item() == 235.0
    assert core.state.hp[0, 2].item() == 257.0, core.state.hp[0, 2]

    # Burst is scheduled as separate shots, not multiplied into one impact.
    clear(core)
    place(core, 0, apoc, 0, 8.0, 10.0)
    place(core, 1, tank, 1, 10.0, 10.0, 1000.0)
    core.state.mission[0, 0] = ATTACK_MISSION
    core.state.target[0, 0] = 1
    act, move, tgt, build = action(core, 0, ATTACK, 1)
    hit_steps = []
    burst_phases = []
    last_hp = 1000.0
    for step in range(20):
        core.step(act, move, tgt, build)
        now = core.state.hp[0, 1].item()
        if now < last_hp:
            hit_steps.append(step)
            burst_phases.append(int(core.state.burst_index[0, 0]))
            last_hp = now
        if now <= 800.0:
            break
    assert len(hit_steps) >= 2, hit_steps
    assert hit_steps[0] != hit_steps[1], hit_steps
    assert burst_phases[0] != burst_phases[1], burst_phases
    assert core.state.hp[0, 1].item() == 800.0, core.state.hp[0, 1]

    # Tech gates: GI needs a barracks; the starter building is already valid.
    clear(core)
    unlocked = core.tech_unlocked()
    assert not bool(unlocked[0, 0, gi])
    assert bool(unlocked[0, 0, barracks])
    place(core, 0, barracks, 0, 6.0, 6.0)
    unlocked = core.tech_unlocked()
    assert bool(unlocked[0, 0, gi])
    core.state.prod_type.fill_(-1)
    core.state.money.fill_(1000.0)
    build = torch.full((1, cfg.players), -1, dtype=torch.long,
                       device=core.device)
    build[0, 0] = gi
    core.step(torch.zeros_like(core.state.type_id),
              torch.zeros((1, cfg.max_entities, 2), device=core.device),
              torch.full_like(core.state.type_id, -1), build)
    assert int(core.state.prod_type[0, 0]) == gi

    # Low-power production multiplier from [General].  The native engine
    # clamps the low-power speed to [.5, .8], then applies MultipleFactory
    # cumulatively for extra factories.
    clear(core)
    core.state.power_ratio[0, 0] = 0.5
    assert abs(float(core.production_speed()[0, 0]) - 0.5) < 1e-6
    core.state.power_ratio[0, 0] = 0.9
    assert abs(float(core.production_speed()[0, 0]) - 0.8) < 1e-6
    core.state.power_ratio[0, 0] = 1.0
    assert abs(float(core.production_speed()[0, 0]) - 1.0) < 1e-6
    place(core, 0, barracks, 0, 6.0, 6.0)
    place(core, 1, barracks, 0, 8.0, 6.0)
    core.state.prod_type[0, 0] = gi
    assert abs(float(core.production_speed()[0, 0]) - 1.25) < 1e-6

    # Building placement: a ready building uses explicit player coordinates.
    clear(core)
    building = names.index("building")
    core.state.prod_type[0, 0] = building
    core.state.prod_timer[0, 0] = 0.0
    build = torch.full((1, cfg.players), -1, dtype=torch.long,
                       device=core.device)
    build[0, 0] = building
    bx = torch.tensor([[6.0, 1.0]], device=core.device)
    by = torch.tensor([[7.0, 1.0]], device=core.device)
    core.step(torch.zeros_like(core.state.type_id),
              torch.zeros((1, cfg.max_entities, 2), device=core.device),
              torch.full_like(core.state.type_id, -1), build,
              build_x=bx, build_y=by)
    placed = core.state.alive[0] & (core.state.type_id[0] == building)
    assert bool(placed.any())
    slot = int(placed.long().argmax())
    assert abs(float(core.state.x[0, slot]) - 6.0) < 1e-5
    assert abs(float(core.state.y[0, slot]) - 7.0) < 1e-5

    # Terrain mask: a blocked cell must not be entered by local steering.
    clear(core)
    place(core, 0, gi, 0, 5.5, 5.5)
    core.state.mission[0, 0] = MOVE_MISSION
    core.state.dest_x[0, 0] = 8.5
    core.state.dest_y[0, 0] = 5.5
    core.state.passable[0, 5, 6] = False
    act, move, tgt, build = action(core, 0, 0)
    for _ in range(30):
        core.step(act, move, tgt, build)
        gx = int(round(float(core.state.x[0, 0])))
        gy = int(round(float(core.state.y[0, 0])))
        assert not (gx == 6 and gy == 5)

    print("TENSOR_SYSTEMS_OK", dev,
          "projectile_hp", 235.0, "splash_secondary_hp", 257.0,
          "tech_gate_ok", True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
