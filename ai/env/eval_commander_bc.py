"""Run a commander BC checkpoint in Native for a short closed-loop smoke."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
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
import torch  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, ACTION_HEADS, masked_valid)
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_policy import CommanderPolicy  # noqa: E402
from env.faststate import FastState  # noqa: E402
from env.game_manager import (GameManager, hidden_desktop_startupinfo,  # noqa: E402
                              kill_by_dir, wait_for_match_async)
from env.native_commander_adapter import (CommanderItem,  # noqa: E402
                                          NativeCommanderAdapter)
from env import ra2_types as T  # noqa: E402

INST = AI / "instances" / "env127"
PORT = 14648


def set_units(text: str, units: int) -> str:
    if re.search(r"(?m)^UnitCount=", text):
        return re.sub(r"(?m)^UnitCount=.*$", "UnitCount=%d" % units,
                      text, count=1)
    return text.replace("[Settings]\n",
                        "[Settings]\nUnitCount=%d\n" % units, 1)


def set_key(text: str, key: str, value: str) -> str:
    pattern = re.compile(r"(?m)^%s=.*$" % re.escape(key))
    repl = "%s=%s" % (key, value)
    if pattern.search(text):
        return pattern.sub(repl, text, count=1)
    return text.replace("[Settings]\n", "[Settings]\n" + repl + "\n", 1)


def set_handicap(text: str, value: int) -> str:
    pattern = re.compile(r"(?ms)(^\[HouseHandicaps\]\s*\n)(.*?)(?=^\[|\Z)")
    match = pattern.search(text)
    if not match:
        return text + "\n[HouseHandicaps]\nMulti2=%d\n" % value
    body = re.sub(r"(?m)^Multi2=.*$", "Multi2=%d" % value,
                  match.group(2))
    return text[:match.start(2)] + body + text[match.end(2):]


def catalog_from_state(sm):
    items = []
    kinds = {}
    # Our house type's bit for the engine's Owner/ForbiddenHouses tests.  The
    # engine tests ``1u << HouseTypeClass::ArrayIndex2`` (LuaAPI-src YRpp
    # HouseClass.h:658) but the bridge only publishes ``Type->ArrayIndex``;
    # a mismatch would not fail loudly, so the engine-verdict backstop in the
    # adapter (settled PRODUCE code 30 -> illegal) stays the ground truth.
    # ADAPTER_HOUSE_FILTER prints the verdicts for spot checks.  -1 means
    # "no ForbiddenHouses at all" (TechnoTypeClass::InForbiddenHouses).
    # ``sm`` may be a pyra2yr StateContainer (houses live on ``.s``) or the
    # protobuf state itself.
    state = getattr(sm, "s", sm)
    me = next((h for h in getattr(state, "houses", ()) if h.current_player),
              None)
    my_bit = (1 << int(getattr(me, "type_array_index", 0))) if me else 0
    blocked: list[str] = []
    item_id = 0
    for native in sm.query_type_class(p=".+"):
        kind = {
            T._proto.ABSTRACT_TYPE_BUILDINGTYPE: 1,
            T._proto.ABSTRACT_TYPE_UNITTYPE: 3,
            T._proto.ABSTRACT_TYPE_INFANTRYTYPE: 2,
            T._proto.ABSTRACT_TYPE_AIRCRAFTTYPE: 4,
        }.get(getattr(native, "type", None))
        if kind is None:
            continue
        name = str(getattr(native, "name", ""))
        kinds[int(native.pointer_self)] = int(kind)
        if item_id < 1024:
            forbidden = int(getattr(native, "forbidden_houses", -1))
            forbidden_here = (me is not None and forbidden != -1 and
                              bool(forbidden & my_bit))
            if forbidden_here:
                blocked.append(name)
            items.append(CommanderItem(
                item_id=item_id, pointer_self=int(native.pointer_self),
                array_index=int(native.array_index), rtti=int(native.type),
                kind=int(kind), cost=int(getattr(native, "cost", 0) or 0),
                strength=int(getattr(native, "strength", 0) or 0),
                name=name, is_refinery="Refinery" in name,
                is_base="Construction Yard" in name,
                prerequisites=tuple(int(p) for p in getattr(
                    native, "prerequisites", ()) or ()),
                forbidden_here=forbidden_here))
            item_id += 1
    if me is not None:
        print("ADAPTER_HOUSE_FILTER faction=%s bit=0x%x blocked=%d %s" % (
            str(getattr(me, "faction", "?")), my_bit, len(blocked),
            ",".join(blocked[:16])), flush=True)
    return items, kinds


def choose(model, obs, mask, device):
    grid = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
    entities = torch.from_numpy(obs["entities"]).unsqueeze(0).to(device)
    entity_mask = torch.from_numpy(obs["entity_mask"]).unsqueeze(0).to(device)
    glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
    with torch.no_grad():
        logits, _ = model(grid, entities, entity_mask, glob)
    values = {}
    for name in ("mode", "group", "unit_slot", "target_slot",
                 "target_x", "target_y", "item_id", "queue"):
        m = np.asarray(mask[name], dtype=bool)
        v = logits[name][0].detach().cpu().numpy().copy()
        if m.any():
            idx = int(np.argmax(np.where(m, v, -1e9)))
        else:
            idx = -1
        values[name] = idx
    mode = values["mode"]
    group = values["group"]
    unit = values["unit_slot"] if group == int(GroupMode.SLOT) else -1
    target_slot = values["target_slot"] if mode in (
        int(CommandMode.ATTACK), int(CommandMode.RETURN)) else -1
    target_x = values["target_x"] if mode in (
        int(CommandMode.MOVE), int(CommandMode.DEFEND),
        int(CommandMode.SCOUT), int(CommandMode.RETREAT),
        int(CommandMode.ATTACK)) else -1
    target_y = values["target_y"] if target_x >= 0 else -1
    item_id = values["item_id"] if mode in (
        int(CommandMode.PRODUCE), int(CommandMode.BUILD)) else -1
    queue = values["queue"] if item_id >= 0 else 0
    return CommanderAction(
        mode=mode, group=group, unit_slot=unit, target_slot=target_slot,
        target_x=target_x, target_y=target_y, item_id=item_id, queue=queue)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=2)
    ap.add_argument("--handicap", type=int, default=2)
    args = ap.parse_args()
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    gm = GameManager(game_dir=INST, ws_port=PORT)
    M = None
    fs = None
    try:
        checkpoint = torch.load(args.model, map_location="cpu")
        model = CommanderPolicy(global_dim=int(checkpoint["global_dim"]))
        model.load_state_dict(checkpoint["model"])
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty",
                           str(args.ai_difficulty))
        scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("COMMANDER_EVAL_STARTED pid=%d" % proc.pid, flush=True)
        M = Manager(address="127.0.0.1", port=PORT)
        M.poll_frequency = 5
        M.start()
        ok = await wait_for_match_async(timeout=300, ws_port=PORT, manager=M)
        if not ok:
            print("COMMANDER_EVAL_NO_MATCH", flush=True)
            return 2
        items, kinds = catalog_from_state(M.state)
        type_ids = {item.pointer_self: item.item_id for item in items}
        fs = FastState(PORT)
        if not fs.open(30):
            return 3
        adapter = NativeCommanderAdapter(
            fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True)
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        accepted = rejected = commands = 0
        mode_counts = Counter()
        group_counts = Counter()
        t0 = time.time()
        for step in range(args.steps):
            mask = adapter.observe()
            if mask is None:
                await asyncio.sleep(0.02)
                continue
            obs = encoder.encode(adapter.snapshot, adapter.map_grid,
                                 type_kinds=adapter.type_kinds,
                                 own_house=adapter.own_house)
            action = choose(model, obs, mask, device)
            if not masked_valid(mask, action):
                action = CommanderAction(mode=CommandMode.NOOP,
                                         group=GroupMode.ALL)
            result = adapter.translate(action, generation=adapter.generation)
            if result["ok"]:
                accepted += 1
                commands += int(result["commands"])
                mode_counts[CommandMode(int(action.mode)).name] += 1
                group_counts[GroupMode(int(action.group)).name] += 1
            else:
                rejected += 1
            if step % 50 == 0:
                print("COMMANDER_EVAL step=%d frame=%s action=%s ok=%d "
                      "reject=%d commands=%d modes=%s units=%d"
                      % (step, adapter.snapshot.get("frame"),
                         CommandMode(int(action.mode)).name,
                         accepted, rejected, commands,
                         np.nonzero(mask["mode"])[0].tolist(),
                         int(mask["unit_slot"].sum())), flush=True)
            await asyncio.sleep(0.02)
        print("COMMANDER_EVAL_RESULT steps=%d accepted=%d rejected=%d "
              "commands=%d modes=%s groups=%s wall=%.1fs"
              % (args.steps, accepted, rejected, commands,
                 dict(mode_counts), dict(group_counts),
                 time.time() - t0), flush=True)
        return 0 if rejected <= max(2, args.steps // 50) else 4
    finally:
        try:
            if M is not None:
                await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass
        if fs is not None:
            fs.close()
        spawn.write_text(original, encoding="latin-1")
        kill_by_dir(INST)
        gm.stop_tunnel()
        print("COMMANDER_EVAL_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
