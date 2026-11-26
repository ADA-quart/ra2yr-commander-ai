"""Record fair 8-head commander decisions from the rule teacher.

Usage:
  conda run -n ra2ai python ai/env/record_commander.py --steps 600 \
      --sample-every 2 --out ai/runs/commander_teacher_v0.npz

The script launches one hidden env127 match, restores spawn.ini in finally,
and records the same mask and fair observation the learner will receive.
"""
from __future__ import annotations

import argparse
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

from env.commander_contract import masked_valid  # noqa: E402
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_teacher import choose_teacher_action  # noqa: E402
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


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--sample-every", type=int, default=2)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=None,
                    help="override AIPlayers (otherwise keep spawn.ini)")
    ap.add_argument("--ai-difficulty", type=int, default=None,
                    help="override AIDifficulty (otherwise keep spawn.ini)")
    ap.add_argument("--handicap", type=int, default=None,
                    help="override [HouseHandicaps] Multi2")
    ap.add_argument("--out", default=str(AI / "runs" /
                                         "commander_teacher_v0.npz"))
    args = ap.parse_args()
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    gm = GameManager(game_dir=INST, ws_port=PORT)
    M = None
    fs = None
    samples = []
    try:
        scenario = set_units(original, args.units)
        if args.ai_players is not None:
            scenario = set_key(scenario, "AIPlayers",
                               str(args.ai_players))
        if args.ai_difficulty is not None:
            scenario = set_key(scenario, "AIDifficulty",
                               str(args.ai_difficulty))
        if args.handicap is not None:
            scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("COMMANDER_MATCH_STARTED pid=%d" % proc.pid, flush=True)
        M = Manager(address="127.0.0.1", port=PORT)
        M.poll_frequency = 5
        M.start()
        ok = await wait_for_match_async(timeout=300, ws_port=PORT, manager=M)
        print("COMMANDER_MATCH_READY", ok, flush=True)
        if not ok:
            return 2
        items, kinds = catalog_from_state(M.state)
        type_ids = {item.pointer_self: item.item_id for item in items}
        fs = FastState(PORT)
        if not fs.open(30):
            print("COMMANDER_FASTSTATE_FAILED", flush=True)
            return 3
        adapter = NativeCommanderAdapter(
            fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True)
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        last_key = None
        t0 = time.time()
        for step in range(args.steps):
            mask = adapter.observe()
            if mask is None:
                await asyncio.sleep(0.05)
                continue
            decision = choose_teacher_action(adapter)
            action = decision.action
            if not masked_valid(mask, action):
                action = None
            if action is not None and (step % args.sample_every == 0 or
                                       action.tuple() != last_key):
                result = adapter.translate(action, generation=adapter.generation)
                if not result["ok"]:
                    print("COMMANDER_DISPATCH_REJECT step=%d %s"
                          % (step, result["reason"]), flush=True)
                    result = None
                else:
                    obs = encoder.encode(
                        adapter.snapshot, adapter.map_grid,
                        type_kinds=adapter.type_kinds,
                        own_house=adapter.own_house)
                    samples.append({
                        **obs,
                        "action": action.tuple(),
                        "mask": {k: np.asarray(v, dtype=np.int8).copy()
                                 for k, v in mask.items()},
                        "reason": decision.reason,
                        "frame": int(adapter.snapshot.get("frame", 0)),
                    })
                    last_key = action.tuple()
            else:
                result = None
            if step % 50 == 0:
                print("COMMANDER_RECORD step=%d frame=%s samples=%d action=%s"
                      % (step, adapter.snapshot.get("frame"), len(samples),
                         decision.reason), flush=True)
            if result is not None and result["commands"]:
                await asyncio.sleep(0.05)
            else:
                await asyncio.sleep(0.02)
        if not samples:
            print("COMMANDER_DATASET_EMPTY", flush=True)
            return 4
        actions = np.asarray([s["action"] for s in samples], dtype=np.int64)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_version": np.asarray([2], dtype=np.int64),
            "entities": np.asarray([s["entities"] for s in samples]),
            "entity_mask": np.asarray([s["entity_mask"] for s in samples]),
            "grid": np.asarray([s["grid"] for s in samples]),
            "global_": np.asarray([s["global"] for s in samples]),
            "action": actions,
            "reason": np.asarray([s["reason"] for s in samples]),
            "frame": np.asarray([s["frame"] for s in samples],
                                dtype=np.int64),
        }
        for i, name in enumerate(("mode", "group", "unit_slot",
                                  "target_slot", "target_x", "target_y",
                                  "item_id", "queue")):
            payload["label_" + name] = actions[:, i]
            payload["mask_" + name] = np.asarray(
                [s["mask"][name] for s in samples], dtype=np.int8)
        np.savez_compressed(out, **payload)
        print("COMMANDER_DATASET_OK samples=%d path=%s wall=%.1fs"
              % (len(samples), out, time.time() - t0), flush=True)
        return 0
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
        print("COMMANDER_RECORD_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
