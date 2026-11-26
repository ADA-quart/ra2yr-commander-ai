"""Does a *produced* harvester start mining on its own?

One harvester is the whole economy today: ``commander_teacher._first_item`` never
buys a miner, so a single 1500-decision episode earns ~1.8 credits per decision
and cannot pay for both an army and a second ore income.  The rule that the
miner must never be ordered is fixed (``_select_units`` drops it for every
group), but whether a *newly built* one needs the first HARVEST click has never
been measured -- the opening's starting miner is already on mission 10 because
the map hands it out that way, which proves nothing about one delivered from a
War Factory.

This probe buys exactly one miner, sends no order to anything, and then reports
the new object's native mission, cargo and the house money slope, so one episode
decides between "the teacher may buy miners" and "spread the starting ones".

Usage:
    python -u env/_miner_probe.py --instance env127 --map dry_heat --steps 400
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.native_commander_adapter import (NATIVE_MISSION_HARVEST,  # noqa: E402
                                          NATIVE_MISSION_RETURN,
                                          NativeCommanderAdapter)
from env.ra2_env import RA2Env  # noqa: E402

MISSION_NAMES = {NATIVE_MISSION_HARVEST: "harvest",
                 NATIVE_MISSION_RETURN: "return"}


def miner_rows(base, cargo, names):
    """Own harvester objects: ``slot:mission:x,y:cargo`` for every one standing."""
    out = []
    objects = base._objects
    if not objects.size:
        return out
    own = int(base._own_house)
    for slot in range(len(objects)):
        row = objects[slot]
        if int(row[2]) != own or not (int(row[6]) & 1):
            continue
        name = names.get(int(row[1]), "")
        if "miner" not in name.lower():
            continue
        load = float(cargo[slot]) if slot < len(cargo) else -1.0
        out.append("%s:%s(%s):%d,%d:load=%.1f:hp=%d"
                   % (int(slot), MISSION_NAMES.get(int(row[10]), int(row[10])),
                      name, int(row[3]) // 256, int(row[4]) // 256, load,
                      int(row[5])))
    return out


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--map", default="dry_heat")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    args = ap.parse_args()

    inst = AI / "instances" / args.instance
    digits = "".join(c for c in args.instance if c.isdigit())
    port = args.port or (14521 + int(digits) if digits else 14648)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    env = None
    try:
        import pyra2yr
        name = args.map if args.map.endswith(".map") else args.map + ".map"
        src = Path(pyra2yr.__file__).resolve().parent / "data" / name
        if not src.is_file():
            print("MINER_MAP_MISSING %s" % src, flush=True)
            return 2
        spawnmap = inst / "spawnmap.ini"
        spawnmap.write_bytes(src.read_bytes())
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty", str(args.ai_difficulty))
        scenario = set_handicap(scenario, 0)
        spawn.write_text(scenario, encoding="latin-1")

        env = RA2Env(port=port, game_dir=str(inst),
                     frame_skip=max(1, args.frame_skip),
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        t_open = time.time()
        while not env.opening_done and time.time() - t_open < 420:
            env.step(0)
        if not env.opening_done:
            print("MINER_OPENING_TIMEOUT wall=%.1fs" % (time.time() - t_open),
                  flush=True)
            return 5
        print("MINER_OPENING done wall=%.1fs" % (time.time() - t_open), flush=True)

        M = env.M
        fs = env.fs
        items, kinds = catalog_from_state(M.state)
        names = {int(it.pointer_self): it.name for it in items}
        pmap = M.state.sc.prerequisite_map if M.state.sc.has_initials() else None
        base = NativeCommanderAdapter(fs, items=items, type_kinds=kinds,
                                      require_discovered=True, fair_view=True,
                                      prerequisite_map=pmap)
        mask = base.observe()
        legal = np.asarray(mask["item_id"], dtype=np.int8)
        miners = [it for it in items if int(it.kind) == int(QueueKind.VEHICLE)
                  and "miner" in it.name.lower()]
        print("MINER_CATALOG miners=%d" % len(miners), flush=True)
        for it in sorted(miners, key=lambda it: it.cost):
            print("MINER_ITEM id=%s legal=%d cost=%s preq=%s triple=(%s,%s,%s) %s"
                  % (int(it.item_id), int(legal[int(it.item_id)]), it.cost,
                     tuple(int(p) for p in it.prerequisites),
                     hex(int(it.pointer_self)), int(it.array_index),
                     int(it.rtti), it.name), flush=True)
        picked = [it for it in miners if legal[int(it.item_id)]]
        if not picked:
            print("MINER_NO_LEGAL verdict=illegal", flush=True)
            return 4
        item = min(picked, key=lambda it: it.cost)
        print("MINER_PICK id=%d name=%s cost=%d" % (int(item.item_id), item.name,
                                                    int(item.cost)), flush=True)
        before = miner_rows(base, np.asarray(fs.read().get("cargo", []),
                                             dtype=np.float32), names)
        print("MINER_BEFORE money=%d rows=[%s]" % (base._money,
                                                   " ".join(before)), flush=True)
        n_before = len(before)

        action = CommanderAction(mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                                 item_id=int(item.item_id),
                                 queue=int(QueueKind.VEHICLE))
        res = base.translate(action, generation=base.generation)
        print("MINER_PRESS ok=%s cmds=%s why=%s seqs=%s"
              % (res["ok"], res["commands"], res["reason"], res["seqs"]), flush=True)
        if not res["ok"] or int(res["commands"]) == 0:
            return 6

        money0 = int(base._money)
        born_at = None
        for step in range(args.steps):
            frame0 = int(base.snapshot.get("frame", 0) or 0) if base.snapshot else 0
            base.observe()
            cargo = np.asarray((base.snapshot or {}).get(
                "cargo", np.zeros(len(base._objects), dtype=np.float32)),
                dtype=np.float32)
            rows = miner_rows(base, cargo, names)
            if born_at is None and len(rows) > n_before:
                born_at = step
                print("MINER_BORN step=%d money=%d rows=[%s]"
                      % (step, int(base._money), " ".join(rows)), flush=True)
            if born_at is not None and step % 25 == 0:
                print("MINER_WATCH step=%d frame=%d money=%d delta=%d rows=[%s]"
                      % (step, frame0, int(base._money),
                         int(base._money) - money0, " ".join(rows)), flush=True)
            if born_at is not None and step - born_at >= 150:
                new = [r for r in rows]
                print("MINER_VERDICT born=%d watched=%d money_delta=%d rows=[%s]"
                      % (born_at, step - born_at, int(base._money) - money0,
                         " ".join(new)), flush=True)
                harvesting = [r for r in rows if ":harvest" in r or ":return" in r]
                print("MINER_AUTO_HARVEST %d/%d" % (len(harvesting), len(rows)),
                      flush=True)
                return 0
            if args.frame_skip > 0:
                target = frame0 + args.frame_skip
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    s = fs.read()
                    if s is not None and int(s.get("frame", 0) or 0) >= target:
                        break
                    await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.02)
        print("MINER_NEVER_BORN steps=%d money_delta=%d rows=[%s]"
              % (args.steps, int(base._money) - money0,
                 " ".join(miner_rows(base, np.asarray(
                     (base.snapshot or {}).get("cargo", []), dtype=np.float32),
                     names))), flush=True)
        return 7
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
