"""P0 smoke: observe, mask and dispatch the 8-head commander in native.

This intentionally runs one hidden env127 match and restores its spawn.ini.
It is a bridge smoke, not a training run and not a performance benchmark.
"""
from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.faststate import CAP_DISCOVERED, FastState  # noqa: E402
from env.game_manager import (GameManager,  # noqa: E402
                              kill_by_dir,
                              hidden_desktop_startupinfo,
                              wait_for_match_async)
from env.native_commander_adapter import (CommanderItem,  # noqa: E402
                                          NativeCommanderAdapter)
from env import ra2_types as T  # noqa: E402


INST = AI / "instances" / "env127"
PORT = 14648
STEPS = 300


def set_units(text: str, units: int) -> str:
    if re.search(r"(?m)^UnitCount=", text):
        return re.sub(r"(?m)^UnitCount=.*$", "UnitCount=%d" % units,
                      text, count=1)
    return text.replace("[Settings]\n",
                        "[Settings]\nUnitCount=%d\n" % units, 1)


def catalog_from_state(sm):
    items = []
    kinds = {}
    item_id = 0
    for native in sm.query_type_class(p=".+"):
        kind = {
            T._proto.ABSTRACT_TYPE_BUILDINGTYPE: QueueKind.BUILDING,
            T._proto.ABSTRACT_TYPE_UNITTYPE: QueueKind.VEHICLE,
            T._proto.ABSTRACT_TYPE_INFANTRYTYPE: QueueKind.INFANTRY,
            T._proto.ABSTRACT_TYPE_AIRCRAFTTYPE: QueueKind.AIRCRAFT,
        }.get(getattr(native, "type", None))
        if kind is None:
            continue
        name = str(getattr(native, "name", ""))
        kinds[int(native.pointer_self)] = int(kind)
        if item_id >= 1024:
            continue
        items.append(CommanderItem(
            item_id=item_id,
            pointer_self=int(native.pointer_self),
            array_index=int(native.array_index),
            rtti=int(native.type),
            kind=int(kind),
            cost=int(getattr(native, "cost", 0) or 0),
            strength=int(getattr(native, "strength", 0) or 0),
            name=name,
            is_refinery="Refinery" in name,
            is_base="Construction Yard" in name,
        ))
        item_id += 1
    return items, kinds


def pick_move(adapter: NativeCommanderAdapter):
    mask = adapter.mask
    slots = np.nonzero(mask["unit_slot"])[0]
    if slots.size == 0:
        return None
    slot = int(slots[0])
    x, y = adapter._object_cell(slot)
    for radius in range(1, 25):
        for dx in range(-radius, radius + 1):
            for dy in (-radius, radius):
                tx, ty = x + dx, y + dy
                if 0 <= tx < adapter._map_width and \
                        0 <= ty < adapter._map_height and \
                        adapter._cell_valid((tx, ty)):
                    return CommanderAction(
                        mode=CommandMode.MOVE, group=GroupMode.SLOT,
                        unit_slot=slot, target_x=tx, target_y=ty)
        for dy in range(-radius + 1, radius):
            for dx in (-radius, radius):
                tx, ty = x + dx, y + dy
                if 0 <= tx < adapter._map_width and \
                        0 <= ty < adapter._map_height and \
                        adapter._cell_valid((tx, ty)):
                    return CommanderAction(
                        mode=CommandMode.MOVE, group=GroupMode.SLOT,
                        unit_slot=slot, target_x=tx, target_y=ty)
    return CommanderAction(
        mode=CommandMode.NOOP, group=GroupMode.ALL)


async def main() -> int:
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    gm = GameManager(game_dir=INST, ws_port=PORT)
    M = None
    fs = None
    try:
        spawn.write_text(set_units(original, 8), encoding="latin-1")
        gm.stop_game()
        gm.ensure_tunnel()
        # GameManager intentionally targets game_ai1; env127 has its own DLL
        # and must be launched from its own directory for this bridge test.
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("MATCH_STARTED", True, "pid", proc.pid,
              "dir", INST, flush=True)
        M = Manager(address="127.0.0.1", port=PORT)
        M.poll_frequency = 5
        M.start()
        ok = await wait_for_match_async(timeout=300, ws_port=PORT, manager=M)
        print("MATCH_READY", ok, flush=True)
        if not ok:
            return 3
        items, kinds = catalog_from_state(M.state)
        fs = FastState(PORT)
        if not fs.open(30):
            print("FASTSTATE_OPEN_FAILED", flush=True)
            return 4
        adapter = NativeCommanderAdapter(
            fs, items=items, type_kinds=kinds, require_discovered=True,
            fair_view=True)
        ok_count = 0
        reject_count = 0
        command_count = 0
        discovered_seen = 0
        t0 = time.time()
        for step in range(STEPS):
            mask = adapter.observe()
            if mask is None:
                reject_count += 1
                await asyncio.sleep(0.02)
                continue
            snap = adapter.snapshot
            discovered_seen = max(
                discovered_seen,
                int(np.count_nonzero(
                    (np.asarray(snap["objects"])[:, 6] & (1 << 8)) != 0)),
            )
            action = pick_move(adapter) if step % 8 == 0 else \
                CommanderAction(mode=CommandMode.NOOP,
                                group=GroupMode.ALL)
            result = adapter.translate(action, generation=adapter.generation)
            if result["ok"]:
                ok_count += 1
                command_count += int(result["commands"])
            else:
                reject_count += 1
            if step % 50 == 0:
                stats = fs.command_stats()
                slots = np.nonzero(adapter.mask["unit_slot"])[0]
                first_cell = (adapter._object_cell(int(slots[0]))
                              if slots.size else None)
                checks = []
                if first_cell is not None:
                    x0, y0 = first_cell
                    checks = [(dx, dy, adapter._cell_valid((x0 + dx, y0 + dy)))
                              for dx, dy in ((2, 0), (-2, 0), (0, 2),
                                             (0, -2), (1, 1))]
                print("SMOKE_STEP step=%d frame=%s units=%d targets=%d "
                      "x=%d y=%d map=%s pass=%s cell=%s checks=%s psum=%d "
                      "known=%d "
                      "ok=%d rej=%d cmds=%d consumed=%s dropped=%s"
                      % (step, snap.get("frame"),
                         int(adapter.mask["unit_slot"].sum()),
                         int(adapter.mask["target_slot"].sum()),
                         int(adapter.mask["target_x"].sum()),
                         int(adapter.mask["target_y"].sum()),
                         (adapter._map_width, adapter._map_height),
                         (None if adapter._passable is None
                          else adapter._passable.shape),
                         first_cell,
                         checks,
                         (0 if adapter._passable is None
                          else int(adapter._passable.sum())),
                         (0 if adapter._known_cells is None
                          else int(adapter._known_cells.sum())),
                         ok_count, reject_count, command_count,
                         stats.get("executed"), stats.get("dropped")),
                      flush=True)
            await asyncio.sleep(0.05)
        elapsed = time.time() - t0
        stats = fs.command_stats()
        meta = fs.meta() or {}
        print("SMOKE_RESULT steps=%d elapsed=%.1fs ok=%d rejected=%d "
              "commands=%d discovered=%d capabilities=%s consumed=%s "
              "errors=%s"
              % (STEPS, elapsed, ok_count, reject_count, command_count,
                 discovered_seen, meta.get("capabilities"),
                 stats.get("executed"), stats.get("errors")), flush=True)
        return 0 if reject_count <= max(2, STEPS // 50) else 5
    finally:
        try:
            if M is not None:
                await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass
        if fs is not None:
            fs.close()
        spawn.write_text(original, encoding="latin-1")
        # Only clean up the env127 test process; game_ai1 may be a manual
        # instance the user is using.
        kill_by_dir(INST)
        gm.stop_tunnel()
        print("SMOKE_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
