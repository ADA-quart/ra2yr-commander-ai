"""Convert native FastState snapshots into the Tensor Core state contract.

The pointer -> semantic id maps are supplied explicitly.  This keeps the
adapter honest: the native oracle remains the source of truth, while the
tensor core only receives types and entities that the rule extractor has
actually classified.
"""
from __future__ import annotations

from typing import Mapping, Optional

import torch

from .tensor_core import (ATTACK_MISSION, HARVEST_MISSION, IDLE, MOVE_MISSION,
                          RETURN_MISSION, TensorState, TypeTable)


NATIVE_MISSION_MAP = {
    1: ATTACK_MISSION,   # Mission_Attack
    2: MOVE_MISSION,     # Mission_Move
    3: MOVE_MISSION,     # Mission_QMove
    10: HARVEST_MISSION, # Mission_Harvest
    12: RETURN_MISSION,  # Mission_Return
    13: IDLE,            # Mission_Stop
}
NATIVE_PRODUCTION_STEPS = 54


def resolve_map_shape(snap, map_width: Optional[int] = None,
                      map_height: Optional[int] = None,
                      map_cells: Optional[int] = None) -> tuple[int, int]:
    """Resolve rectangular map dimensions, with explicit args taking priority."""
    if map_cells is not None:
        width = height = int(map_cells)
    else:
        size = snap.get("map_size") if hasattr(snap, "get") else None
        width = map_width
        height = map_height
        if width is None and size is not None:
            width = int(size[0])
        if height is None and size is not None:
            height = int(size[1])
        if width is None:
            width = int(snap.get("map_width", 64))
        if height is None:
            height = int(snap.get("map_height", width))
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError("map dimensions must be positive")
    return width, height


def snapshot_to_state(snap, type_map: Mapping[int, int],
                      house_to_player: Mapping[int, int],
                      types: TypeTable, max_entities: int,
                      device: str | torch.device = "cpu",
                      team_of_player: Mapping[int, int] | None = None,
                      map_width: Optional[int] = None,
                      map_height: Optional[int] = None,
                      map_cells: Optional[int] = None) -> TensorState:
    dev = torch.device(device)
    B, N = 1, int(max_entities)
    P = 2
    width, height = resolve_map_shape(
        snap, map_width=map_width, map_height=map_height,
        map_cells=map_cells)
    hs = snap["houses"]
    objs = snap["objects"]
    zf = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=dev)
    zl = lambda *shape: torch.zeros(*shape, dtype=torch.long, device=dev)
    zbool = lambda *shape: torch.zeros(*shape, dtype=torch.bool, device=dev)
    s = TensorState(
        type_id=torch.full((B, N), -1, dtype=torch.long, device=dev),
        owner=torch.full((B, N), -1, dtype=torch.long, device=dev),
        hp=zf(B, N), max_hp=zf(B, N), x=zf(B, N), y=zf(B, N),
        dest_x=zf(B, N), dest_y=zf(B, N),
        path_x=zf(B, N), path_y=zf(B, N),
        target=torch.full((B, N), -1, dtype=torch.long, device=dev),
        cooldown=zf(B, N), ammo=zf(B, N),
        burst_left=zl(B, N), burst_timer=zf(B, N),
        burst_index=zl(B, N),
        mission=zl(B, N), alive=zbool(B, N),
        proj_alive=zbool(B, N),
        proj_owner=torch.full((B, N), -1, dtype=torch.long, device=dev),
        proj_type=torch.full((B, N), -1, dtype=torch.long, device=dev),
        proj_target=torch.full((B, N), -1, dtype=torch.long, device=dev),
        proj_timer=zf(B, N), proj_x=zf(B, N), proj_y=zf(B, N),
        money=zf(B, P), income=zf(B, P),
        prod_type=torch.full((B, P), -1, dtype=torch.long, device=dev),
        prod_timer=zf(B, P), step=zl(B), done=zbool(B), winner=zl(B),
        player_team=torch.zeros((B, P), dtype=torch.long, device=dev),
        passable=torch.ones((B, height, width),
                            dtype=torch.bool, device=dev),
        power_out=zf(B, P),
        power_drain=zf(B, P),
        power_ratio=torch.ones((B, P), dtype=torch.float32, device=dev),
        power_ratio_exact=zbool(B, P),
        cargo=zf(B, N),
        ore=zf(B, height, width),
    )
    teams = team_of_player or {0: 0, 1: 1}
    for p in range(P):
        s.player_team[:, p] = int(teams.get(p, p))
    for i in range(int(hs.shape[0])):
        p = int(house_to_player.get(int(hs[i, 0]), -1))
        if 0 <= p < P:
            s.money[0, p] = float(hs[i, 1])
            s.power_out[0, p] = float(hs[i, 2])
            s.power_drain[0, p] = float(hs[i, 3])
            if "power_ratio" in snap:
                s.power_ratio[0, p] = float(snap["power_ratio"][i])
                s.power_ratio_exact[0, p] = True
    # Player row 0 is the current player; row 1 is the first non-current
    # house.  Callers can pass their own house_to_player map for other seats.
    m = min(int(objs.shape[0]), N)
    if m:
        o = objs[:m]
        type_ptrs = o[:, 1].astype("uint64")
        owners = o[:, 2].astype("uint64")
        mapped_type = torch.tensor(
            [int(type_map.get(int(p), -1)) for p in type_ptrs],
            dtype=torch.long, device=dev)
        mapped_owner = torch.tensor(
            [int(house_to_player.get(int(h), -1)) for h in owners],
            dtype=torch.long, device=dev)
        valid_type = mapped_type >= 0
        on_map = (o[:, 6] & 1).astype(bool)
        alive = torch.tensor(on_map, dtype=torch.bool, device=dev) & \
            (torch.tensor(o[:, 5], dtype=torch.float32, device=dev) > 0) & \
            valid_type & (mapped_owner >= 0)
        s.type_id[0, :m] = mapped_type
        s.owner[0, :m] = mapped_owner
        s.hp[0, :m] = torch.tensor(o[:, 5], dtype=torch.float32, device=dev)
        safe_type = mapped_type.clamp_min(0)
        s.max_hp[0, :m] = types.max_hp[safe_type]
        s.x[0, :m] = torch.tensor(o[:, 3], dtype=torch.float32,
                                  device=dev) / 256.0
        s.y[0, :m] = torch.tensor(o[:, 4], dtype=torch.float32,
                                  device=dev) / 256.0
        s.dest_x[0, :m] = torch.tensor(o[:, 7], dtype=torch.float32,
                                       device=dev) / 256.0
        s.dest_y[0, :m] = torch.tensor(o[:, 8], dtype=torch.float32,
                                       device=dev) / 256.0
        s.path_x[0, :m] = s.dest_x[0, :m]
        s.path_y[0, :m] = s.dest_y[0, :m]
        s.alive[0, :m] = alive
        native_missions = torch.tensor(
            o[:, 10], dtype=torch.long, device=dev)
        mapped_missions = torch.full_like(native_missions, IDLE)
        for native, tensor_mission in NATIVE_MISSION_MAP.items():
            mapped_missions[native_missions == native] = tensor_mission
        s.mission[0, :m] = torch.where(
            alive, mapped_missions, torch.zeros_like(mapped_missions))
        if "burst_index" in snap:
            native_phase = torch.tensor(
                snap["burst_index"][:m], dtype=torch.long,
                device=dev)
            burst_n = types.burst[safe_type].clamp_min(1.0).long()
            s.burst_index[0, :m] = torch.where(
                alive, native_phase % burst_n, torch.zeros_like(native_phase))
        if "cargo" in snap:
            s.cargo[0, :m] = torch.tensor(
                snap["cargo"][:m], dtype=torch.float32, device=dev)
        if "reload_left" in snap:
            s.cooldown[0, :m] = torch.tensor(
                snap["reload_left"][:m], dtype=torch.float32, device=dev)
        if "ammo" in snap:
            s.ammo[0, :m] = torch.tensor(
                snap["ammo"][:m], dtype=torch.float32, device=dev)
    if "factory_queue" in snap:
        queue = snap["factory_queue"]
        progress = snap["factories"][:, 2]
        owners = snap["factories"][:, 0]
        for i in range(int(queue.shape[0])):
            p = int(house_to_player.get(int(owners[i]), -1))
            if not 0 <= p < P or int(queue[i, 0]) == 0:
                continue
            type_id = int(type_map.get(int(queue[i, 0]), -1))
            if type_id < 0:
                continue
            s.prod_type[0, p] = type_id
            s.prod_timer[0, p] = float(max(
                0, NATIVE_PRODUCTION_STEPS - int(progress[i])))
    s.step[0] = int(snap["frame"])
    cur = [i for i in range(int(hs.shape[0])) if (int(hs[i, 4]) & 2)]
    if cur:
        me = cur[0]
        p = int(house_to_player.get(int(hs[me, 0]), 0))
        defeated = bool(int(hs[me, 4]) & 1)
        won = bool(int(hs[me, 4]) & 4)
        s.done[0] = defeated or won
        s.winner[0] = (1 - p) if defeated else (p if won else -1)
    return s


def snapshots_to_batch(snaps, type_map: Mapping[int, int],
                       house_to_player: Mapping[int, int],
                       types: TypeTable, max_entities: int,
                       device: str | torch.device = "cpu",
                       team_of_player: Mapping[int, int] | None = None,
                       map_width: Optional[int] = None,
                       map_height: Optional[int] = None,
                       map_cells: Optional[int] = None) -> TensorState:
    """Stack one-row snapshot states into a TensorState batch."""
    if not snaps:
        raise ValueError("at least one snapshot is required")
    parts = [snapshot_to_state(
        s, type_map, house_to_player, types, max_entities,
        device=device, team_of_player=team_of_player,
        map_width=map_width, map_height=map_height,
        map_cells=map_cells) for s in snaps]
    passable_shapes = {
        tuple(part.passable.shape[1:]) for part in parts
    }
    if len(passable_shapes) != 1:
        raise ValueError(
            "all snapshots in a batch must have the same map dimensions, "
            f"got {sorted(passable_shapes)}")
    out = {}
    for name in vars(parts[0]):
        out[name] = torch.cat([getattr(p, name) for p in parts], dim=0)
    return TensorState(**out)

