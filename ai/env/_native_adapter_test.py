"""Offline test of the Tensor Core -> native command adapter."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.native_adapter import (NATIVE_ATTACK, NATIVE_MISSION_HARVEST,  # noqa: E402
                                NATIVE_MISSION_RETURN, NATIVE_MOVE,
                                NativeTensorAdapter, NativeTypeCommand,
                                build_type_commands)
from env.ra2_map import load_ra2_map  # noqa: E402
from env.tensor_core import (ATTACK, HARVEST, MOVE, N_GLOBAL_OBS,  # noqa: E402
                             RETURN, load_type_specs)


class FakeFS:
    def __init__(self, snap, map_grid=None):
        self.snap = snap
        self.map_grid = map_grid
        self.calls = []

    def read(self):
        return self.snap

    def read_map_grid(self):
        return self.map_grid

    def enqueue_unit_order(self, action, objects, **kwargs):
        self.calls.append(("unit", int(action), list(objects), kwargs))
        return len(self.calls)

    def enqueue_produce(self, pointer, array_index, rtti):
        self.calls.append(("produce", int(pointer), int(array_index),
                           int(rtti)))
        return len(self.calls)

    def enqueue_unit_mission(self, mission, objects, **kwargs):
        self.calls.append(("mission", int(mission), list(objects), kwargs))
        return len(self.calls)


class FakeType:
    def __init__(self, name, pointer, array_index, rtti):
        self.name = name
        self.pointer_self = pointer
        self.array_index = array_index
        self.type = rtti


class FakeSM:
    def __init__(self, types):
        self.types = types

    def query_type_class(self, p):
        return self.types


def main() -> int:
    hs = np.zeros((2, 16), dtype=np.uint32)
    hs[0, 0] = 1001
    hs[0, 1] = 1234
    hs[0, 4] = 2
    hs[1, 0] = 1002
    hs[1, 1] = 1002
    objs = np.zeros((4, 16), dtype=np.uint32)
    rows = [
        (1001, 100, 1001, 10 * 256, 10 * 256, 100, 1),
        (1002, 200, 1001, 12 * 256, 10 * 256, 400, 1),
        (1003, 200, 1002, 50 * 256, 50 * 256, 400, 1),
        (1004, 300, 1002, 54 * 256, 54 * 256, 1000, 1),
    ]
    for i, (selfp, typ, house, x, y, hp, flags) in enumerate(rows):
        objs[i, :7] = [selfp, typ, house, x, y, hp, flags]
    snap = {"houses": hs, "objects": objs, "frame": 7,
            "map_seq": 3}
    quick = np.ones((128, 96), dtype=np.uint8)
    passability = np.zeros((128, 96), dtype=np.uint8)
    # Impassable, not QuickPassable=0: the latter is a ramp-entry test and
    # does not make an open-ground cell unwalkable.
    passability[5, 10] = 6
    map_grid = {
        "width": 96,
        "height": 128,
        "map_seq": 3,
        "quick": quick,
        "passability": passability,
    }
    fs = FakeFS(snap, map_grid)
    specs = load_type_specs(AI / "env" / "tensor_rules.json")
    catalog, missing = build_type_commands(
        FakeSM([
            FakeType("GI", 100, 0, 14),
            FakeType("Grizzly Battle Tank", 200, 1, 0),
            FakeType("Allied Power Plant", 300, 2, 5),
        ]),
        specs[:3],
    )
    assert not missing, missing
    assert catalog[0] == NativeTypeCommand(100, 0, 14)
    assert catalog[1] == NativeTypeCommand(200, 1, 0)
    assert catalog[2] == NativeTypeCommand(300, 2, 5)
    adapter = NativeTensorAdapter(
        fs, specs,
        type_map={100: 0, 200: 1, 300: 2},
        house_to_player={1001: 0, 1002: 1},
        type_commands={0: NativeTypeCommand(9001, 0, 0)},
        max_entities=32, device="cpu",
    )
    grid, glob = adapter.observe()
    assert grid.shape == (1, 9, 64, 64)
    assert glob.shape == (1, N_GLOBAL_OBS)
    assert adapter.core.state.passable.shape == (1, 128, 96)
    assert not bool(adapter.core.state.passable[0, 5, 10])
    # Map rotation: a new map_seq replaces both dimensions and the mask.
    fs.snap["map_seq"] = 4
    fs.map_grid = {
        "width": 40,
        "height": 20,
        "map_seq": 4,
        "quick": np.zeros((20, 40), dtype=np.uint8),
        "passability": np.full((20, 40), 6, dtype=np.uint8),
    }
    adapter.observe()
    assert (adapter.cfg.map_width, adapter.cfg.map_height) == (40, 20)
    assert adapter.core.state.passable.shape == (1, 20, 40)
    assert not bool(adapter.core.state.passable.any())
    n = adapter.cfg.max_entities
    a = torch.zeros((1, n), dtype=torch.long)
    move = torch.zeros((1, n, 2), dtype=torch.float32)
    target = torch.full((1, n), -1, dtype=torch.long)
    build = torch.full((1, 2), -1, dtype=torch.long)
    a[0, 0] = MOVE
    move[0, 0] = torch.tensor([20.0, 30.0])
    a[0, 1] = ATTACK
    target[0, 1] = 2
    build[0, 0] = 0
    result = adapter.dispatch(a, move, target, build)
    assert result["commands"] == 3, result
    assert any(c[0] == "unit" and c[1] == NATIVE_MOVE and
               c[2] == [1001] for c in fs.calls)
    assert any(c[0] == "unit" and c[1] == NATIVE_ATTACK and
               c[2] == [1002] and c[3]["target_object"] == 1003
               for c in fs.calls)
    assert any(c[0] == "produce" and c[1:] == (9001, 0, 0)
               for c in fs.calls)

    # Economy missions use exact native Harvest/Return mission IDs.
    playable = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    cmin = next(i for i, s in enumerate(playable) if s.section == "CMIN")
    garefn = next(i for i, s in enumerate(playable) if s.section == "GAREFN")
    eco_hs = np.zeros((1, 16), dtype=np.uint32)
    eco_hs[0, 0] = 1001
    eco_hs[0, 4] = 2
    eco_objs = np.zeros((2, 16), dtype=np.uint32)
    eco_objs[0, :7] = [2001, 100, 1001, 5 * 256, 5 * 256, 1000, 1]
    eco_objs[1, :7] = [2002, 300, 1001, 9 * 256, 5 * 256, 1000, 1]
    eco_snap = {"houses": eco_hs, "objects": eco_objs, "frame": 8,
                "map_seq": 5}
    eco_grid = {
        "width": 40,
        "height": 20,
        "map_seq": 5,
        "quick": np.ones((20, 40), dtype=np.uint8),
        "passability": np.zeros((20, 40), dtype=np.uint8),
    }
    eco_fs = FakeFS(eco_snap, eco_grid)
    eco = NativeTensorAdapter(
        eco_fs, playable, type_map={100: cmin, 300: garefn},
        house_to_player={1001: 0}, max_entities=16, device="cpu")
    eco.observe()
    eco.core.state.ore[0, 12, 12] = 100.0
    eco_act = torch.zeros((1, 16), dtype=torch.long)
    eco_move = torch.zeros((1, 16, 2), dtype=torch.float32)
    eco_act[0, 0] = HARVEST
    eco_move[0, 0] = torch.tensor([12.5, 12.5])
    eco.dispatch(eco_act, eco_move, target, build)
    assert any(c[0] == "mission" and c[1] == NATIVE_MISSION_HARVEST and
               c[2] == [2001] and c[3]["x"] == 3200
               for c in eco_fs.calls), eco_fs.calls
    eco_fs.calls.clear()
    eco_act[0, 0] = RETURN
    eco.dispatch(eco_act, eco_move, target, build)
    assert any(c[0] == "mission" and c[1] == NATIVE_MISSION_RETURN and
               c[2] == [2001] and c[3]["target_object"] == 2002
               for c in eco_fs.calls), eco_fs.calls

    # Offline map-file fallback: dimensions and outside-map holes only.
    map_path = (AI / "game_ai1" / "Maps" / "Yuri's Revenge" /
                "2_across_the_frost.map")
    map_data = load_ra2_map(map_path)
    fs_map = FakeFS(snap, None)
    adapter_map = NativeTensorAdapter(
        fs_map, specs,
        type_map={100: 0, 200: 1, 300: 2},
        house_to_player={1001: 0, 1002: 1},
        max_entities=32, map_data=map_data, device="cpu",
    )
    adapter_map.observe()
    assert (adapter_map.cfg.map_width, adapter_map.cfg.map_height) == (
        90, 240)
    assert adapter_map.core.state.passable.shape == (1, 240, 90)
    hole = np.argwhere(map_data.tile_ids < 0)
    assert len(hole) > 0
    hy, hx = map(int, hole[0])
    assert not bool(adapter_map.core.state.passable[0, hy, hx])
    print("NATIVE_ADAPTER_OK", "commands", result["commands"],
          "calls", len(fs.calls), "map", map_data.width, map_data.height)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
