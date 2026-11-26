"""Measure which ``AIDifficulty`` integer is actually the strongest AI tier.

`rulesmd.ini` says the AI's per-difficulty arrays are ``h,m,e`` (line 81, 89,
298, 308) but line 295's prose claims "easy, normal, and hard" for the same
ordering, so the mapping from ``AIDifficulty=0/1/2`` to those columns is not
settled by the file.  This probe plays a fixed passive policy after the scripted
opening and counts what the enemy AI builds of the kinds those arrays steer --
base-defense structures (``AlliedBaseDefenses`` / ``SovietBaseDefenses`` /
``ThirdBaseDefenses``, rulesmd 3084-3086) and walls (every ``Wall=yes``
section) -- plus how fast it kills us.

Run once per tier, same instance config, then compare::

    python -u env/_ai_tier_probe.py --instance env4 --difficulty 0
    ... --difficulty 1 ... --difficulty 2
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_contract import QueueKind  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)

RULES = AI / "data" / "rulesmd.ini"


def defense_and_wall_names() -> tuple[set[str], set[str]]:
    """Type names the AI's base-defense arrays and the wall flag refer to."""
    text = RULES.read_bytes().decode("latin-1")
    sections: dict[str, dict[str, str]] = {}
    cur = None
    for line in text.splitlines():
        head = re.match(r"\s*\[([^\]]+)\]", line)
        if head:
            cur = head.group(1)
            sections.setdefault(cur, {})
            continue
        kv = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*([^;]*)", line)
        if kv and cur is not None:
            sections[cur].setdefault(kv.group(1), kv.group(2).strip())

    def name_of(type_id: str) -> str:
        raw = sections.get(type_id, {})
        return raw.get("Name", type_id)

    def lookup(section: str, key: str) -> str:
        for sec, kv in sections.items():
            if sec.lower() == section:
                return kv.get(key, "")
        return ""

    # The defense lists live in [AI], not [General].
    defenses: set[str] = set()
    for key in ("AlliedBaseDefenses", "SovietBaseDefenses", "ThirdBaseDefenses"):
        for type_id in lookup("ai", key).split(","):
            if type_id.strip():
                defenses.add(name_of(type_id.strip()))
    # Only structures count: warheads also carry a ``Wall=`` key (it means
    # "damage multiplier against walls", not "this object is a wall").
    walls = {name_of(sec) for sec, kv in sections.items()
             if kv.get("Wall", "").lower().startswith("y") and "Owner" in kv}
    return defenses, walls


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env4")
    ap.add_argument("--difficulty", type=int, required=True)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--probe-frames", default="6000,10000,14000,18000")
    ap.add_argument("--max-steps", type=int, default=1600,
                    help="env steps of passive play after the opening")
    args = ap.parse_args()

    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    scenario = set_units(original, args.units)
    scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
    scenario = set_key(scenario, "AIDifficulty", str(args.difficulty))
    scenario = set_handicap(scenario, args.handicap)
    spawn.write_text(scenario, encoding="latin-1")

    defenses, walls = defense_and_wall_names()
    probes = sorted(int(v) for v in args.probe_frames.split(",") if v.strip())
    env = None
    try:
        env = RA2Env(port=port, game_dir=str(inst), frame_skip=args.frame_skip,
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        print("TIER_PROBE_START instance=%s port=%d difficulty=%d "
              "defense_types=%d wall_types=%d"
              % (args.instance, port, args.difficulty, len(defenses),
                 len(walls)), flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("TIER_PROBE_OPENING ok=%d steps=%d info=%s"
              % (int(ok), steps, {k: str(v)[:40] for k, v in info.items()}),
              flush=True)
        if not ok:
            return 2

        bundle = build_bundle(env)
        base = bundle["base"]
        items = bundle["items"]
        type_names = {int(it.pointer_self): it.name for it in items.values()}
        building_types = {int(it.pointer_self) for it in items.values()
                          if int(it.kind) == int(QueueKind.BUILDING)}

        def counts() -> dict:
            raw = getattr(env, "_last_snap", None) or env.fs.read()
            if raw is None:
                return {}
            objs = np.asarray(raw["objects"], dtype=np.uint32)
            if objs.size == 0:
                return {}
            flags = objs[:, 6].astype(np.int64)
            house = objs[:, 2].astype(np.int64)
            on_map = (flags & 1).astype(bool)
            real = set()
            for i, row in enumerate(raw["houses"]):
                if i < len(raw["factions"]) and \
                        raw["factions"][i] in ("Neutral", "Special"):
                    continue
                if int(row[4]) & 1:
                    continue
                real.add(int(row[0]))
            own = int(base.own_house)
            enemy = (np.isin(house, list(real)) & (house != own) &
                     (house != 0) & on_map)
            types = objs[:, 1].astype(np.int64)
            is_bld = np.isin(types, list(building_types))
            names = [type_names.get(int(t), "?")
                     for t in types[(enemy & is_bld).nonzero()[0]]]
            defense_n = sum(1 for n in names if n in defenses)
            wall_n = sum(1 for n in names if n in walls)
            my_hp, enemy_hp, _money, my_b = env._side_value_fast(raw)
            return {"frame": int(raw.get("frame", 0)),
                    "enemy_bld": len(names), "enemy_defense": defense_n,
                    "enemy_wall": wall_n, "enemy_units":
                    int((enemy & ~is_bld).sum()),
                    "enemy_hp": round(float(enemy_hp), 1),
                    "my_hp": round(float(my_hp), 1), "my_bld": int(my_b),
                    "top": sorted(set(names), key=names.count, reverse=True)[:4]}

        print("TIER_PROBE diff=%d opening=%s" % (args.difficulty, counts()),
              flush=True)
        nxt = 0
        frame = 0
        for step in range(args.max_steps):
            _, _, term, trunc, item = env.step(int(Action.NOOP))
            frame = snapshot_frame(env)
            while nxt < len(probes) and frame >= probes[nxt]:
                print("TIER_PROBE diff=%d step=%d %s"
                      % (args.difficulty, step, counts()), flush=True)
                nxt += 1
            if term or trunc:
                print("TIER_PROBE_END diff=%d step=%d outcome=%s frame=%d %s"
                      % (args.difficulty, step, item.get("outcome"),
                         frame, counts()), flush=True)
                return 0
        print("TIER_PROBE_END diff=%d step=%d outcome=timeout frame=%d %s"
              % (args.difficulty, args.max_steps, frame, counts()), flush=True)
        return 0
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
        spawn.write_text(original, encoding="latin-1")
        print("TIER_PROBE_SPAWN_RESTORED", flush=True)


def snapshot_frame(env) -> int:
    raw = getattr(env, "_last_snap", None) or (env.fs.read() if env.fs else None)
    return int((raw or {}).get("frame", 0))


if __name__ == "__main__":
    sys.exit(main())
