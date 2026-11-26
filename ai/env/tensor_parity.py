"""Independent FastState -> observation reference for Tensor Core parity."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .tensor_core import (N_GLOBAL_OBS, TensorCore, TensorCoreConfig,
                          TypeTable)
from .tensor_snapshot import resolve_map_shape, snapshot_to_state


@dataclass(frozen=True)
class ParityResult:
    grid_max_abs: float
    glob_max_abs: float
    grid_mismatch: int
    glob_mismatch: int


def reference_from_snapshot(snap, type_map, house_to_player, types: TypeTable,
                            grid: int = 64,
                            map_width: int | None = None,
                            map_height: int | None = None,
                            map_cells: int | None = None,
                            max_steps: int = 300):
    """Build the expected grid/global directly from raw FastState arrays."""
    hs = np.asarray(snap["houses"])
    objs = np.asarray(snap["objects"])
    map_w, map_h = resolve_map_shape(
        snap, map_width=map_width, map_height=map_height,
        map_cells=map_cells)
    g = np.zeros((9, grid, grid), dtype=np.float32)
    glob = np.zeros((N_GLOBAL_OBS,), dtype=np.float32)
    if len(objs) == 0:
        return g, glob
    ptrs = objs[:, 1].astype(np.uint64)
    owners = objs[:, 2].astype(np.uint64)
    tids = np.array([int(type_map.get(int(p), -1)) for p in ptrs],
                    dtype=np.int64)
    oids = np.array([int(house_to_player.get(int(h), -1)) for h in owners],
                    dtype=np.int64)
    on_map = (objs[:, 6] & 1).astype(bool)
    hp = objs[:, 5].astype(np.float32)
    valid = on_map & (tids >= 0) & (oids >= 0) & (hp > 0)
    tid_safe = np.clip(tids, 0, types.n_types - 1)
    built = types.is_building.cpu().numpy()[tid_safe]
    my = oids == 0
    # The snapshot bridge uses owner 0 for the current player.
    cur = [i for i in range(len(hs)) if int(hs[i, 4]) & 2]
    cur_house = int(hs[cur[0], 0]) if cur else 0
    my = oids == int(house_to_player.get(cur_house, 0))
    enemy = valid & ~my
    my_u = valid & my & ~built
    en_u = enemy & ~built
    my_b = valid & my & built
    en_b = enemy & built

    x = (objs[:, 3].astype(np.float32) / 256.0) * (grid / max(1, map_w))
    y = (objs[:, 4].astype(np.float32) / 256.0) * (grid / max(1, map_h))
    gx = np.trunc(x).astype(np.int64).clip(0, grid - 1)
    gy = np.trunc(y).astype(np.int64).clip(0, grid - 1)

    def add(ch, mask, value):
        np.add.at(g[ch], (gy[mask], gx[mask]), value[mask])

    one = np.ones_like(hp, dtype=np.float32)
    add(0, my_u, one)
    add(1, en_u, one)
    add(2, my_b, one)
    add(3, en_b, one)
    ratio = np.clip(hp / types.max_hp.cpu().numpy()[tid_safe].clip(1.0),
                    0.0, 1.0)
    add(4, my_u, ratio)
    add(5, en_u, ratio)
    add(6, my_u, types.value.cpu().numpy()[tid_safe] / 50.0)
    add(7, en_u, types.value.cpu().numpy()[tid_safe] / 50.0)
    g[:8] = np.clip(g[:8], 0.0, 5.0) / 5.0

    my_u_n, en_u_n = float(my_u.sum()), float(en_u.sum())
    my_b_n, en_b_n = float(my_b.sum()), float(en_b.sum())
    cur_money = 0.0
    done = 0.0
    winner = 0.0
    if cur:
        c = cur[0]
        cur_money = float(hs[c, 1])
        defeated = bool(int(hs[c, 4]) & 1)
        won = bool(int(hs[c, 4]) & 4)
        done = 1.0 if (defeated or won) else 0.0
        p = int(house_to_player.get(int(hs[c, 0]), 0))
        winner = ((1 - p) if defeated else (p if won else -1)) / 2.0
    power = np.ones(2, dtype=np.float32)
    if "power_ratio" in snap:
        for i in range(len(hs)):
            p = int(house_to_player.get(int(hs[i, 0]), -1))
            if 0 <= p < 2:
                power[p] = float(snap["power_ratio"][i])
    storage = types.storage.cpu().numpy()[tid_safe].clip(1.0)
    cargo = (np.asarray(snap.get("cargo", objs[:, 0] * 0.0),
                        dtype=np.float32))
    harvester = types.harvester.cpu().numpy()[tid_safe] & valid
    refinery = types.refinery.cpu().numpy()[tid_safe] & valid
    cargo_fraction = np.clip(cargo / storage, 0.0, 1.0)
    cargo_mean = float((cargo_fraction * harvester).sum() /
                       max(1.0, harvester.sum()))
    useful = valid & ~built
    ammo = np.asarray(snap.get("ammo", objs[:, 0] * 0.0),
                      dtype=np.float32).clip(0.0, 255.0)
    reload = np.asarray(snap.get("reload_left", objs[:, 0] * 0.0),
                        dtype=np.float32).clip(0.0, 255.0)
    ammo_mean = float((ammo * useful).sum() / max(1.0, useful.sum()))
    reload_mean = float((reload * useful).sum() / max(1.0, useful.sum()))
    prod_active = 0.0
    prod_timer = 0.0
    if "factory_queue" in snap and "factories" in snap:
        q = np.asarray(snap["factory_queue"])
        fac = np.asarray(snap["factories"])
        for i in range(len(q)):
            p = int(house_to_player.get(int(fac[i, 0]), -1))
            if p == 0 and int(q[i, 0]) != 0:
                if int(q[i, 0]) in type_map:
                    prod_active = 1.0
                    prod_timer = max(0.0, 54.0 - float(fac[i, 2])) / 54.0
                break
    glob[:] = np.array([
        cur_money / 10000.0,
        0.0,
        my_u_n / 50.0,
        en_u_n / 50.0,
        my_b_n / 30.0,
        en_b_n / 30.0,
        float(snap["frame"]) / max(1, max_steps),
        done,
        winner,
        (my_u_n + 1.0) / (en_u_n + 1.0) / 10.0,
        power[0],
        power[1],
        cargo_mean,
        float(harvester.sum()) / 20.0,
        float(refinery.sum()) / 10.0,
        prod_active,
        prod_timer,
        ammo_mean / 64.0,
        reload_mean / 255.0,
    ], dtype=np.float32)
    return g, glob


def compare_snapshot(snap, type_map, house_to_player, types: TypeTable,
                     max_entities: int, grid: int = 64,
                     map_width: int | None = None,
                     map_height: int | None = None,
                     map_cells: int | None = None,
                     device: str = "cuda",
                     type_specs=None) -> ParityResult:
    map_w, map_h = resolve_map_shape(
        snap, map_width=map_width, map_height=map_height,
        map_cells=map_cells)
    state = snapshot_to_state(
        snap, type_map, house_to_player, types, max_entities, device=device,
        map_width=map_w, map_height=map_h)
    cfg = TensorCoreConfig(
        batch_size=1, max_entities=max_entities, grid=grid,
        map_width=map_w, map_height=map_h, device=device,
    )
    core = TensorCore(cfg, type_specs=type_specs)
    core.state = state
    gt, globt = core.observe()
    gr, globr = reference_from_snapshot(
        snap, type_map, house_to_player, types, grid=grid,
        map_width=map_w, map_height=map_h, max_steps=cfg.max_steps)
    gt = gt[0].detach().cpu().numpy()
    globt = globt[0].detach().cpu().numpy()
    gd = np.abs(gt - gr)
    vd = np.abs(globt - globr)
    return ParityResult(
        grid_max_abs=float(gd.max()) if gd.size else 0.0,
        glob_max_abs=float(vd.max()) if vd.size else 0.0,
        grid_mismatch=int((gd > 1e-6).sum()),
        glob_mismatch=int((vd > 1e-6).sum()),
    )

