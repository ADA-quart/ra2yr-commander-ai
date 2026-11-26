"""Hidden env127 oracle for burst phase, projectile hit, path, and power.

This is a single-instance, no-training harness.  It never mutates the farm;
it uses the live env127 DLL, samples FastState, and restores a unique backup
in ``finally``.  For a meaningful burst sample the
caller must place a combat unit within weapon range (e.g. a temporary
``UnitCount``/spawn layout on env127); the harness does not change
``spawn.ini`` itself.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import struct
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
INST = AI / "instances" / "env127"
PORT = 14648
BACKUP_PREFIX = "libra2yrcpp.dll.bak_phase_"

sys.path.insert(0, str(AI))

from env.faststate import FastState  # noqa: E402
from env.game_manager import (GameManager, hidden_desktop_startupinfo,  # noqa: E402
                              wait_for_match_async)
from env.native_adapter import NativeTensorAdapter, build_type_commands  # noqa: E402
from env.tensor_core import ATTACK, MOVE, STOP, load_type_specs  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402


def _house_maps(snap):
    hs = np.asarray(snap["houses"])
    current = next((i for i in range(len(hs))
                    if int(hs[i, 4]) & 2), None)
    if current is None:
        raise RuntimeError("no current-player house in FastState")
    current_ptr = int(hs[current, 0])
    out = {current_ptr: 0}
    for i in range(len(hs)):
        ptr = int(hs[i, 0])
        if ptr != current_ptr:
            out[ptr] = 1
    return out


def _decode_float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", int(word)))[0]


async def _probe_power(fs, snap):
    hs = np.asarray(snap["houses"])
    cur = next((i for i in range(len(hs)) if int(hs[i, 4]) & 2), -1)
    if cur >= 0:
        print("POWER_HOUSE self=%d money=%d out=%d drain=%d flags=%d"
              % (int(hs[cur, 0]), int(hs[cur, 1]), int(hs[cur, 2]),
                 int(hs[cur, 3]), int(hs[cur, 4])), flush=True)
    seq = fs.enqueue_power_probe()
    deadline = time.time() + 5.0
    st = {}
    while time.time() < deadline:
        st = fs.command_state(seq)
        if st.get("state") in (2, 3):
            break
        await asyncio.sleep(0.02)
    print("POWER_PROBE ratio=%.6f out=%d drain=%d state=%s"
          % (_decode_float(st.get("reserved0", 0)),
             int(st.get("reserved1", 0)), int(st.get("reserved2", 0)),
             st.get("state")), flush=True)


async def _sample(fs, source_ptr: int, target_ptr: int,
                  duration: float, label: str):
    rows = []
    deadline = time.time() + duration
    while time.time() < deadline:
        snap = fs.read()
        if snap is not None:
            objs = np.asarray(snap["objects"])
            si = np.flatnonzero(objs[:, 0] == source_ptr)
            if si.size:
                i = int(si[0])
                ti = np.flatnonzero(objs[:, 0] == target_ptr)
                j = int(ti[0]) if ti.size else -1
                rows.append((
                    int(snap["frame"]),
                    int(objs[i, 3]), int(objs[i, 4]), int(objs[i, 5]),
                    int(snap["burst_count"][i]),
                    int(snap["burst_index"][i]),
                    int(snap["reload_left"][i]),
                    int(snap["ammo"][i]),
                    int(snap["weapon_slot"][i]),
                    float(snap["cargo"][i]),
                    int(objs[j, 5]) if j >= 0 else -1,
                ))
        await asyncio.sleep(0.01)
    if not rows:
        print("%s empty source=%d" % (label, source_ptr), flush=True)
        return
    compact = [rows[0]]
    for row in rows[1:]:
        if row != compact[-1]:
            compact.append(row)
    print("%s samples=%d transitions=%d first_frame=%d last_frame=%d"
          % (label, len(rows), len(compact), rows[0][0], rows[-1][0]),
          flush=True)
    for row in compact[:32]:
        print("%s_ROW frame=%d x=%d y=%d hp=%d burst=%d idx=%d "
              "reload=%d ammo=%d slot=%d cargo=%.2f target_hp=%d"
              % ((label,) + row), flush=True)


async def _run() -> int:
    os.environ["RA2YRCPP_FASTBRIDGE"] = "1"
    os.environ["RA2YRCPP_FASTCMD"] = "1"
    os.environ["RA2YRCPP_POC_SAVELOAD"] = "serve"

    gm = GameManager(game_dir=INST, ws_port=PORT)
    gm.stop_game()
    # The live env127 DLL already contains the phase/cargo/power/mission ABI.
    # Keep a unique backup and never overwrite it with a stale probe artifact.
    backup = INST / (BACKUP_PREFIX + str(int(time.time())))
    shutil.copy2(INST / "libra2yrcpp.dll", backup)
    m = Manager(address="127.0.0.1", port=PORT)
    m.poll_frequency = 5
    fs = None
    try:
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST),
            startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("spawned pid=%d hidden=1" % proc.pid, flush=True)
        m.start()
        if not await wait_for_match_async(timeout=300, ws_port=PORT, manager=m):
            raise RuntimeError("match did not start")
        fs = FastState(PORT)
        if not fs.open(timeout=15):
            raise RuntimeError("FastState mapping unavailable")
        snap = grid = None
        deadline = time.time() + 60
        while time.time() < deadline:
            snap = fs.read()
            grid = fs.read_map_grid()
            if snap is not None and grid is not None and grid.get("width"):
                break
            await asyncio.sleep(1.0)
        if snap is None or grid is None:
            raise RuntimeError("native state did not become available")
        await _probe_power(fs, snap)

        specs = load_type_specs(AI / "env" /
                                "tensor_rules.playable.manifest.json")
        commands, missing = build_type_commands(m.state, specs)
        if not commands:
            raise RuntimeError("no native type commands")
        type_map = {int(cmd.pointer_self): tid
                    for tid, cmd in commands.items()}
        known_type_ptrs = {int(cmd.pointer_self)
                           for cmd in commands.values()}
        type_by_object = {
            int(row[0]): int(row[1]) for row in np.asarray(snap["objects"])
        }
        unknown_type_ptrs = (
            set(type_by_object.values()) - known_type_ptrs
        )
        for native in m.state.query_type_class(p=".+"):
            if int(getattr(native, "pointer_self", -1)) in unknown_type_ptrs:
                print("UNKNOWN_TYPE ptr=%d name=%s rtti=%s"
                      % (int(native.pointer_self),
                         getattr(native, "name", "?"),
                         getattr(native, "type", "?")), flush=True)
        # Unknown types remain type_id=-1/alive=false in the Tensor snapshot.
        houses = _house_maps(snap)
        adapter = NativeTensorAdapter(
            fs, specs, type_map, houses, type_commands=commands,
            max_entities=4096, device="cpu")
        adapter.observe()
        state = adapter.core.state
        typ = state.type_id[0].clamp_min(0)
        built = adapter.type_table.is_building[typ]
        speed = adapter.type_table.speed[typ]
        damage = adapter.type_table.damage[typ]
        alive = state.alive[0]
        owner = state.owner[0]
        print("COMBAT_ENTITIES=%d"
              % int(((damage > 0) & alive).sum()), flush=True)
        slots = [
            i for i in range(int(state.type_id.shape[1]))
            if (bool(alive[i]) and not bool(built[i]) and
                float(speed[i]) > 0 and float(damage[i]) > 0 and
                int(type_by_object.get(
                    int(adapter.slot_pointers[i]), -1)) in known_type_ptrs)
        ]
        if not slots:
            slots = [i for i in range(int(state.type_id.shape[1]))
                     if bool(alive[i])]
        if not slots:
            raise RuntimeError("no live entities")
        source = next((i for i in slots if int(owner[i]) == 0), slots[0])
        enemy_slots = [
            i for i in range(int(state.type_id.shape[1]))
            if bool(alive[i]) and int(owner[i]) != int(owner[source])
        ]
        combat_enemy_slots = [
            i for i in enemy_slots
            if float(damage[i]) > 0 and
            int(type_by_object.get(int(adapter.slot_pointers[i]), -1))
            in known_type_ptrs
        ]
        if combat_enemy_slots:
            enemy_slots = combat_enemy_slots
        if enemy_slots:
            dist = [
                (float(state.x[0, i] - state.x[0, source]) ** 2 +
                 float(state.y[0, i] - state.y[0, source]) ** 2, i)
                for i in enemy_slots
            ]
            target = min(dist)[1]
        else:
            target = -1
        if target < 0:
            raise RuntimeError("no enemy target")
        source_ptr = int(adapter.slot_pointers[source])
        target_ptr = int(adapter.slot_pointers[target])
        sx = float(state.x[0, source])
        sy = float(state.y[0, source])
        tx = float(state.x[0, target])
        ty = float(state.y[0, target])
        # Move to a clear cell a few cells off the target, then attack.
        passable = state.passable[0].detach().cpu().numpy()
        goal_x, goal_y = tx, ty
        ix, iy = int(round(tx)), int(round(ty))
        for radius in range(2, 7):
            found = None
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    gx, gy = ix + dx, iy + dy
                    if (0 <= gx < passable.shape[1] and
                            0 <= gy < passable.shape[0] and
                            bool(passable[gy, gx])):
                        found = (float(gx) + 0.5, float(gy) + 0.5)
                        break
                if found is not None:
                    break
            if found is not None:
                goal_x, goal_y = found
                break
        print("SELECT source=%d/%d target=%d/%d type=%d/%d pos=%.2f,%.2f "
              "target_pos=%.2f,%.2f"
              % (source, source_ptr, target, target_ptr,
                 int(state.type_id[0, source]), int(state.type_id[0, target]),
                 sx, sy, tx, ty), flush=True)

        n = int(adapter.cfg.max_entities)
        act = torch.zeros((1, n), dtype=torch.long)
        move = torch.zeros((1, n, 2), dtype=torch.float32)
        target_t = torch.full((1, n), -1, dtype=torch.long)
        build = torch.full((1, adapter.cfg.players), -1, dtype=torch.long)
        act[0, source] = MOVE
        move[0, source] = torch.tensor([goal_x, goal_y])
        print("MOVE dispatch=", adapter.dispatch(
            act, move, target_t, build), flush=True)
        await _sample(fs, source_ptr, target_ptr, 2.0, "PATH")

        act.zero_()
        act[0, source] = ATTACK
        target_t[0, source] = target
        print("ATTACK dispatch=", adapter.dispatch(
            act, move, target_t, build), flush=True)
        await _sample(fs, source_ptr, target_ptr, 15.0, "ATTACK")

        act.zero_()
        act[0, source] = STOP
        target_t.fill_(-1)
        print("STOP dispatch=", adapter.dispatch(
            act, move, target_t, build), flush=True)
        print("MISSING_TYPES=%d ENTITIES=%d" % (len(missing), int(alive.sum())),
              flush=True)
        return 0
    finally:
        if fs is not None:
            fs.close()
        try:
            await asyncio.wait_for(m.stop(), timeout=3)
        except Exception:
            pass
        gm.stop_game()
        gm.stop_tunnel()
        if backup.exists():
            shutil.copy2(backup, INST / "libra2yrcpp.dll")
            backup.unlink()
        print("cleanup done; env127 DLL restored", flush=True)


def main() -> int:
    try:
        return asyncio.run(_run())
    except Exception as exc:
        traceback.print_exc()
        print("PHASE_ORACLE ERROR: %s: %s" % (type(exc).__name__, exc),
              flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
