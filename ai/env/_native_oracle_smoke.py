"""Single-instance hidden smoke for the native cell grid + command ring.

This is deliberately a smoke test, not a training-campaign launcher:
  * env127 only
  * hidden Windows desktop
  * no PPO/update loop
  * stops the game and restores the previous DLL in ``finally``

It verifies:
  1. FastState exposes a real map_seq / rectangular cell table
  2. NativeTensorAdapter installs the native QuickPassable mask
  3. MOVE / ATTACK / STOP / PRODUCE commands are accepted by the ring
"""
from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import subprocess
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
INST = AI / "instances" / "env127"
PORT = 14648
ARTIFACT = AI / "runs" / "libra2yrcpp.phaseprobe.dll"

sys.path.insert(0, str(AI))

from env.faststate import FastState  # noqa: E402
from env.game_manager import (GameManager, hidden_desktop_startupinfo,  # noqa: E402
                              wait_for_match_async)
from env.native_adapter import (NativeTensorAdapter,  # noqa: E402
                                build_type_commands)
from env.tensor_core import ATTACK, MOVE, STOP, load_type_specs  # noqa: E402
from env.ra2_types import find_type  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402


def _deploy_dll() -> Path:
    if not ARTIFACT.exists():
        raise FileNotFoundError(ARTIFACT)
    current = INST / "libra2yrcpp.dll"
    backup = INST / "libra2yrcpp.dll.bak_pre_phaseprobe"
    if not backup.exists():
        shutil.copy2(current, backup)
    shutil.copy2(ARTIFACT, current)
    return backup


def _house_maps(snap):
    hs = np.asarray(snap["houses"])
    cur = None
    for i in range(len(hs)):
        if int(hs[i, 4]) & 2:
            cur = i
            break
    if cur is None:
        raise RuntimeError("no current-player house in FastState")
    current_ptr = int(hs[cur, 0])
    out = {current_ptr: 0}
    for i in range(len(hs)):
        ptr = int(hs[i, 0])
        if ptr == current_ptr:
            continue
        out[ptr] = 1
    return out


def _print_grid(grid) -> None:
    quick = np.asarray(grid["quick"])
    passability = np.asarray(grid["passability"])
    print(
        "MAPGRID seq=%d size=%dx%d quick_passable=%d quick_blocked=%d "
        "impassable=%d unknown=%d overlays=%d"
        % (
            int(grid.get("map_seq", -1)),
            int(grid["width"]),
            int(grid["height"]),
            int((quick == 1).sum()),
            int((quick == 0).sum()),
            int((passability == 6).sum()),
            int((np.asarray(grid["overlay_type"]) == 0xFFFF).sum()),
            int((np.asarray(grid["overlay_type"]) != 0xFFFF).sum()),
        ),
        flush=True,
    )


def _first_slot(state, owner: int, mobile_only: bool, is_building):
    typ = state.type_id[0].detach().cpu().numpy()
    owner_a = state.owner[0].detach().cpu().numpy()
    alive = state.alive[0].detach().cpu().numpy()
    safe = np.clip(typ, 0, len(is_building) - 1)
    built = np.asarray(is_building)[safe]
    ok = alive & (owner_a == owner)
    if mobile_only:
        ok &= ~built
    slots = np.flatnonzero(ok)
    return int(slots[0]) if len(slots) else -1


def _house_object(ws, type_ptr: int, house_ptr: int):
    return next(
        (o for o in getattr(ws, "objects", [])
         if o.on_map and int(o.pointer_technotypeclass) == int(type_ptr)
         and int(o.pointer_house) == int(house_ptr)),
        None,
    )


async def _probe_power(fs):
    seq = fs.enqueue_power_probe()
    deadline = time.time() + 5.0
    st = {}
    while time.time() < deadline:
        st = fs.command_state(seq)
        if st.get("state") in (2, 3):
            break
        await asyncio.sleep(0.02)
    ratio = struct.unpack("<f", struct.pack("<I", int(st.get("reserved0", 0))))[0]
    print("POWER_PROBE ratio=%.6f output=%d drain=%d state=%s"
          % (ratio, int(st.get("reserved1", 0)), int(st.get("reserved2", 0)),
             st.get("state")), flush=True)
    return ratio, int(st.get("reserved1", 0)), int(st.get("reserved2", 0))


async def _sample_motion(fs, source_ptr: int, target_ptr: int,
                         duration: float = 1.5):
    """Sample native frame/position/burst/HP fields without mutating state."""
    rows = []
    deadline = time.time() + duration
    while time.time() < deadline:
        snap = fs.read()
        if snap is not None:
            objs = np.asarray(snap["objects"])
            hit = np.flatnonzero(objs[:, 0] == source_ptr)
            if hit.size:
                i = int(hit[0])
                target = np.flatnonzero(objs[:, 0] == target_ptr)
                j = int(target[0]) if target.size else -1
                rows.append((
                    int(snap["frame"]),
                    int(objs[i, 3]), int(objs[i, 4]), int(objs[i, 5]),
                    int(snap["burst_count"][i]),
                    int(snap["burst_index"][i]),
                    int(snap["reload_left"][i]),
                    int(snap["ammo"][i]),
                    int(snap["weapon_slot"][i]),
                    int(objs[j, 5]) if j >= 0 else -1,
                ))
        await asyncio.sleep(0.01)
    if not rows:
        print("MOTION empty source=%d" % source_ptr, flush=True)
        return
    # Collapse identical consecutive rows, preserving phase transitions.
    compact = [rows[0]]
    for row in rows[1:]:
        if row != compact[-1]:
            compact.append(row)
    print("MOTION source=%d target=%d samples=%d transitions=%d"
          % (source_ptr, target_ptr, len(rows), len(compact)), flush=True)
    for row in compact[:24]:
        print("MOTION_ROW frame=%d x=%d y=%d hp=%d burst=%d idx=%d "
              "reload=%d ammo=%d slot=%d target_hp=%d"
              % row, flush=True)


async def _probe_damage_matrix(fs, sm) -> list[tuple[str, int, int, int, int]]:
    wanted = []
    for name in ("SA", "AP"):
        seq = fs.enqueue_warhead_by_name(name)
        deadline = time.time() + 5.0
        st = {}
        while time.time() < deadline:
            st = fs.command_state(seq)
            if st.get("state") in (2, 3):
                break
            await asyncio.sleep(0.02)
        ptr = int(st.get("reserved0", 0))
        if st.get("state") == 2 and ptr:
            wanted.append((name, ptr))
    if not wanted:
        print("DAMAGE_PROBE skipped: no warhead types", flush=True)
        return []
    rows = []
    for name, wh_ptr in wanted:
        for damage in (15, 65, 100):
            for armor in (0, 5):
                for distance in (0, 1, 2, 5, 10):
                    seq = fs.enqueue_total_damage_probe(
                        wh_ptr, damage, armor, distance)
                    deadline = time.time() + 5.0
                    st = {}
                    while time.time() < deadline:
                        st = fs.command_state(seq)
                        if st.get("state") in (2, 3):
                            break
                        await asyncio.sleep(0.02)
                    result = int(st.get("reserved0", 0))
                    if result >= 0x80000000:
                        result -= 0x100000000
                    rows.append((name, damage, armor, distance, result))
                    print("DAMAGE_PROBE warhead=%s damage=%d armor=%d "
                          "distance=%d result=%d state=%s"
                          % (name, damage, armor, distance, result,
                             st.get("state")), flush=True)
    return rows


async def _run() -> int:
    os.environ["RA2YRCPP_FASTBRIDGE"] = "1"
    os.environ["RA2YRCPP_FASTCMD"] = "1"
    os.environ["RA2YRCPP_POC_SAVELOAD"] = "serve"

    gm = GameManager(game_dir=INST, ws_port=PORT)
    gm.stop_game()
    backup = _deploy_dll()
    m = Manager(address="127.0.0.1", port=PORT)
    m.poll_frequency = 5
    proc = None
    fs = None
    ok = False
    try:
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"),
             "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST),
            startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("spawned pid=%d hidden=1" % proc.pid, flush=True)
        m.start()
        ok = await wait_for_match_async(timeout=300, ws_port=PORT,
                                        manager=m)
        print("match started:", ok, flush=True)
        if not ok:
            return 2
        for _ in range(20):
            ws0 = m.state.s
            if ws0 is not None and len(getattr(ws0, "objects", [])) > 0:
                break
            await asyncio.sleep(1.0)

        fs = FastState(PORT)
        if not fs.open(timeout=15):
            raise RuntimeError("FastState mapping unavailable")
        snap = None
        grid = None
        deadline = time.time() + 60
        while time.time() < deadline:
            snap = fs.read()
            grid = fs.read_map_grid()
            if (snap is not None and grid is not None and
                    grid.get("width") and grid.get("height")):
                break
            await asyncio.sleep(1.0)
        if snap is None or grid is None:
            raise RuntimeError("map grid did not become available")
        _print_grid(grid)
        await _probe_power(fs)
        damage_rows = await _probe_damage_matrix(fs, m.state)
        print("DAMAGE_PROBE_ROWS %d" % len(damage_rows), flush=True)

        specs = load_type_specs(
            AI / "env" / "tensor_rules.playable.manifest.json")
        commands, missing = build_type_commands(m.state, specs)
        if not commands:
            raise RuntimeError("no native type commands resolved")
        type_map = {int(cmd.pointer_self): tid
                    for tid, cmd in commands.items()}
        known_type_ptrs = set(type_map)
        # Scenario-only/spawner types stay unknown.  snapshot_to_state marks
        # them type_id=-1 and alive=false; never alias them to infantry.
        houses = _house_maps(snap)
        if 1 not in houses.values():
            raise RuntimeError("no enemy house resolved")

        adapter = NativeTensorAdapter(
            fs, specs, type_map, houses,
            type_commands=commands, max_entities=4096, device="cpu")
        adapter.observe()
        state = adapter.core.state
        assert state.passable.shape[1:] == (grid["height"], grid["width"])
        assert int(state.passable.sum()) > 0
        print("ADAPTER map=%dx%d entities=%d passable=%d missing_types=%d"
              % (adapter.cfg.map_width, adapter.cfg.map_height,
                 int(state.alive.sum()), int(state.passable.sum()),
                 len(missing)), flush=True)

        built = adapter.type_table.is_building.detach().cpu().numpy()
        objs = np.asarray(snap["objects"])
        slot_by_ptr = {
            int(ptr): i for i, ptr in enumerate(adapter.slot_pointers)
            if i < int(state.alive.shape[1])
        }
        ws = m.state.s
        ws_objects = list(getattr(ws, "objects", [])) if ws is not None else []
        ws_by_ptr = {int(o.pointer_self): o for o in ws_objects}
        fs_ptrs = [int(v) for v in np.asarray(snap["objects"])[:, 0]]
        print("PTRS fs_objects=%d fs_unique=%d adapter_slots=%d "
              "adapter_unique=%d ws_objects=%d ws_unique=%d"
              % (len(fs_ptrs), len(set(fs_ptrs)), len(adapter.slot_pointers),
                 len(set(adapter.slot_pointers)), len(ws_objects),
                 len(ws_by_ptr)), flush=True)
        me = next((h for h in getattr(ws, "houses", [])
                   if h.current_player), None) if ws is not None else None
        me_ptr = int(me.self) if me is not None else -1

        # Make the production path meaningful: if the opening still has a
        # packed MCV, deploy it through the same command ring and wait for the
        # construction yard before sending PRODUCE.
        mcv_type = find_type(m.state, r"Construction\s+Vehicle")
        mcv_obj = (_house_object(ws, mcv_type.pointer_self, me_ptr)
                   if mcv_type is not None else None)
        deploy_seq = 0
        if mcv_obj is not None:
            deploy_seq = fs.enqueue_unit_order(
                1, [int(mcv_obj.pointer_self)], has_coordinates=False)
            print("DEPLOY seq=%d ptr=%d" %
                  (deploy_seq, int(mcv_obj.pointer_self)), flush=True)
            for _ in range(20):
                await asyncio.sleep(1.0)
                cy_type = find_type(m.state, r"Construction\s+Yard")
                if cy_type is not None and _house_object(
                        m.state.s, cy_type.pointer_self, me_ptr) is not None:
                    break
            print("DEPLOY state=%s" %
                  (fs.command_state(deploy_seq) if deploy_seq else {}),
                  flush=True)
            if deploy_seq and fs.command_state(deploy_seq).get("code") != 0:
                raise RuntimeError("deploy command was rejected")
            ws = m.state.s
            ws_objects = list(getattr(ws, "objects", [])) \
                if ws is not None else []
            ws_by_ptr = {int(o.pointer_self): o for o in ws_objects}

        ws_candidates = []
        for obj in ws_objects:
            ptr = int(obj.pointer_self)
            if ptr not in slot_by_ptr or not obj.on_map or obj.health <= 0:
                continue
            mission_v = getattr(obj, "current_mission", -999)
            mission = int(mission_v() if callable(mission_v) else mission_v)
            if mission in (-1, 18):
                continue
            ws_candidates.append((slot_by_ptr[ptr], int(obj.pointer_house),
                                  mission, obj))
        print("WS objects=%d slots=%d candidates=%d"
              % (len(ws_objects), len(slot_by_ptr), len(ws_candidates)),
              flush=True)
        if ws_candidates:
            ws_candidates.sort(
                key=lambda v: (v[1] != me_ptr, v[0]))
            source_slot, source_owner, source_mission, source_obj = \
                ws_candidates[0]
            target_candidates = [
                (slot, owner, obj) for slot, owner, mission, obj
                in ws_candidates if owner != source_owner
            ]
            if not target_candidates:
                target_candidates = [
                    (slot, owner, obj) for slot, owner, mission, obj
                    in ws_candidates if slot != source_slot
                ]
            if target_candidates:
                target_slot, _, target_obj = target_candidates[0]
            else:
                target_slot, target_obj = -1, None
            source_ptr = int(source_obj.pointer_self)
            print("WS SOURCE ptr=%d slot=%d house=%d mission=%d"
                  % (source_ptr, source_slot, source_owner, source_mission),
                  flush=True)
        else:
            source_slot, source_owner, source_mission = -1, -1, -1
            target_slot, target_obj = -1, None
            source_ptr = -1
        # UnitOrderCtx rejects Mission_None (-1) and Mission_Construction (18).
        # Prefer a live unit with a normal mission; a just-started skirmish
        # often has only factories/MCVs with Construction mission.
        if source_slot < 0:
            source_candidates = []
            for i, row in enumerate(objs):
                if not (int(row[6]) & 1) or float(row[5]) <= 0:
                    continue
                if int(row[1]) not in known_type_ptrs:
                    continue
                if int(row[6]) & 4:
                    continue
                mission = int(row[10])
                if mission in (-1, 18):
                    continue
                slot = slot_by_ptr.get(int(row[0]), -1)
                if slot >= 0 and bool(state.alive[0, slot]):
                    source_candidates.append((slot, int(row[2]), mission))
            if source_candidates:
                source_candidates.sort(key=lambda v: (v[1] != 0, v[0]))
                source_slot, source_owner, source_mission = source_candidates[0]
                target_slot = -1
                for slot, ptr in enumerate(adapter.slot_pointers):
                    if slot >= int(state.alive.shape[1]):
                        break
                    if bool(state.alive[0, slot]) and slot != source_slot:
                        target_slot = slot
                        break
                target_obj = None
        if target_slot < 0:
            raise RuntimeError("no second object for move/attack smoke")
        print("SOURCE slot=%d owner=%d mission=%d target=%d"
              % (source_slot, source_owner, source_mission,
                 target_slot), flush=True)
        if source_slot >= 0:
            source_ptr_fs = adapter.slot_pointers[source_slot]
            print("SOURCE ptr fs=%d ws_present=%s"
                  % (source_ptr_fs, source_ptr_fs in ws_by_ptr), flush=True)
        my_unit = source_slot
        my_second = source_slot
        if target_obj is not None:
            tx = float(target_obj.coordinates.x) / 256.0
            ty = float(target_obj.coordinates.y) / 256.0
        else:
            tx = float(state.x[0, target_slot].item())
            ty = float(state.y[0, target_slot].item())
        n = adapter.cfg.max_entities
        move = torch.zeros((1, n, 2), dtype=torch.float32)
        target = torch.full((1, n), -1, dtype=torch.long)
        build = torch.full((1, adapter.cfg.players), -1, dtype=torch.long)
        before = fs.command_stats().get("tail", 0)

        # MOVE
        act = torch.zeros((1, n), dtype=torch.long)
        act[0, my_unit] = MOVE
        move[0, my_unit] = torch.tensor([tx, ty])
        result_move = adapter.dispatch(act, move, target, build)
        if source_slot >= 0 and target_slot >= 0:
            await _sample_motion(
                fs, int(adapter.slot_pointers[source_slot]),
                int(adapter.slot_pointers[target_slot]), duration=1.5)

        # ATTACK (use the same unit only if the match has a small layout)
        act.zero_()
        act[0, my_second] = ATTACK
        target[0, my_second] = target_slot
        result_attack = adapter.dispatch(act, move, target, build)
        if source_slot >= 0 and target_slot >= 0:
            await _sample_motion(
                fs, int(adapter.slot_pointers[source_slot]),
                int(adapter.slot_pointers[target_slot]), duration=2.0)

        # STOP
        act.zero_()
        act[0, my_unit] = STOP
        target.fill_(-1)
        result_stop = adapter.dispatch(act, move, target, build)

        # PRODUCE: choose a resolved building type; this validates the ring
        # path even if the opening has not deployed a factory yet.
        prod_tid = next((tid for tid, spec in enumerate(specs)
                         if spec.section.upper() == "GAPOWR"), -1)
        if prod_tid in commands:
            act.zero_()
            build[0, 0] = prod_tid
            result_produce = adapter.dispatch(act, move, target, build)
        else:
            result_produce = {"commands": 0, "skipped": 1,
                              "reason": "GAPOWR not resolved"}

        print("DISPATCH move=%s attack=%s stop=%s produce=%s"
              % (result_move, result_attack, result_stop, result_produce),
              flush=True)
        await asyncio.sleep(3.0)
        after = fs.command_stats()
        print("CMDRING before=%s after=%s" % (before, after), flush=True)
        seqs = list(range(int(before) + 1, int(after.get("tail", before)) + 1))
        states = [fs.command_state(s) for s in seqs]
        print("CMDSTATES", states[:16], flush=True)
        if after.get("tail", 0) <= before:
            raise RuntimeError("no commands entered the ring")
        if after.get("executed", 0) <= 0:
            raise RuntimeError("ring commands were not executed")
        bad = [s for s in states if s.get("state") != 2 or s.get("code") != 0]
        if after.get("errors", 0) != 0 or bad:
            raise RuntimeError(
                "command ring rejected commands: errors=%s bad=%s"
                % (after.get("errors"), bad))

        # The map table must be byte-stable across the short observation
        # window; a changing map_seq here would indicate a restart race.
        snap2 = fs.read()
        grid2 = fs.read_map_grid()
        if snap2 is not None and grid2 is not None:
            assert (grid2["width"], grid2["height"]) == (
                grid["width"], grid["height"])
            print("MAPSTABLE seq=%s->%s size=%dx%d"
                  % (grid.get("map_seq"), grid2.get("map_seq"),
                     grid2["width"], grid2["height"]), flush=True)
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
        # Keep env127 on its previous binary after the smoke; the new DLL
        # remains available at AI/runs for the next explicit test.
        if backup.exists():
            shutil.copy2(backup, INST / "libra2yrcpp.dll")
        print("cleanup done; env127 DLL restored", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    try:
        return asyncio.run(_run())
    except Exception as exc:
        traceback.print_exc()
        print("SMOKE ERROR: %s: %s" % (type(exc).__name__, exc), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
