"""Does an ATTACK order on an enemy structure land?

target7/target8 measured this and it does not add up: 27 units stood at the
Computer's base for 400 decisions (env1, arctic_circle, `d_army_med` 48 -> 49.6
on a 55-cell map), the enemy building count rose 20 -> 25, and every
`enemy_bld_hp` series in target8 was flat except one 16450 -> 16400 dip.  Enemy
*units* died in the same window (enemy 39 -> 30 at step 650), so the command
channel is not dead in general -- only attacks on structures produce nothing.

Two causes produce the same log and cannot be told apart from it:

  A. the click resolves and the units fire, but the Teacher's target choice
     (tier 0 = Construction Yard, the deepest building) is what fails: the army
     dies to base defence before any structure is in range;
  B. `ClickMission(Mission_Attack, building, cell)` itself is refused for a
     structure.  commands_game.cpp:97 discards the bool, so a refusal is silent
     (commands_yr.cpp:153 is the only path that throws on false).

This probe separates them in one game, no teacher, three phases on the *nearest*
enemy structure of any type (so "too deep" cannot be the explanation):

  A  one ATTACK click on the structure pointer
  B  the same click re-issued every 5 decisions (a mission that the engine
     clears each tick would only work when re-issued)
  C  ATTACK_MOVE onto the structure's cell, re-issued every 5 decisions

Each phase logs the structure's hp, its distance to the nearest own unit, own
army size, and how many own units are on mission 3 (Attack).  The decisive
numbers are the per-phase hp drop and whether the row disappears.

One instance, one game, no training; spawn.ini restored on the way out.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_teacher import _combat_slots, _enemy_targets, _type_name  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.native_commander_adapter import (NATIVE_ATTACK,  # noqa: E402
                                          NATIVE_ATTACK_MOVE,
                                          OBJECT_IS_BUILDING,
                                          OBJECT_IN_LIMBO,
                                          OBJECT_ON_MAP)
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import build_bundle, resolve_instance, run_opening  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env5")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--budget", type=int, default=400,
                    help="env steps per phase; the march is ~50 cells")
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--frame-skip", type=int, default=10)
    args = ap.parse_args()

    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    scenario = set_units(original, args.units)
    scenario = set_key(scenario, "AIPlayers", "1")
    scenario = set_key(scenario, "AIDifficulty", "0")
    scenario = set_handicap(scenario, 0)
    spawn.write_text(scenario, encoding="latin-1")

    env = None
    try:
        env = RA2Env(port=port, game_dir=str(inst), frame_skip=args.frame_skip,
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        fs = env.fs
        print("APROBE_START instance=%s port=%d" % (args.instance, port),
              flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("APROBE_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2

        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base = bundle["base"]

        def observe():
            base.observe()
            return np.asarray(base._objects, dtype=np.uint32)

        def row_of(ptr: int):
            objs = observe()
            hits = np.nonzero(objs[:, 0] == np.uint32(ptr))[0]
            return None if hits.size == 0 else objs[int(hits[0])]

        def cell(slot: int) -> tuple[float, float]:
            o = np.asarray(base._objects, dtype=np.uint32)[slot]
            return (int(o[3]) / 256.0, int(o[4]) / 256.0)

        def army_slots() -> list[int]:
            return [s for s in _combat_slots(base)
                    if int(base._objects[s, 6]) & OBJECT_ON_MAP
                    and not int(base._objects[s, 6]) & OBJECT_IN_LIMBO]

        def pick_structure(exclude: int = 0):
            objs = observe()
            enemies = _enemy_targets(base)
            army = army_slots()
            if not army:
                return None
            ax = np.mean([cell(s)[0] for s in army])
            ay = np.mean([cell(s)[1] for s in army])

            def nearest_dist(slot: int) -> float:
                cx, cy = cell(slot)
                return ((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5

            blds = [s for s in enemies
                    if int(objs[s, 6]) & OBJECT_IS_BUILDING
                    and not int(objs[s, 6]) & OBJECT_IN_LIMBO
                    and int(objs[s, 0]) != exclude]
            if not blds:
                return None
            slot = min(blds, key=nearest_dist)
            return slot, int(objs[slot, 0]), nearest_dist(slot)

        def distance_to(ptr: int) -> tuple[float, float, int]:
            objs = observe()
            army = army_slots()
            hits = np.nonzero(objs[:, 0] == np.uint32(ptr))[0]
            if hits.size == 0 or not army:
                return -1.0, -1.0, len(army)
            t = objs[int(hits[0])]
            tx, ty = int(t[3]) / 256.0, int(t[4]) / 256.0
            ds = sorted(((cell(s)[0] - tx) ** 2 + (cell(s)[1] - ty) ** 2) ** 0.5
                        for s in army)
            return ds[0], ds[len(ds) // 2], len(army)

        def hp_of(ptr: int) -> int:
            objs = observe()
            hits = np.nonzero(objs[:, 0] == np.uint32(ptr))[0]
            return -1 if hits.size == 0 else int(objs[int(hits[0]), 5])

        def attack_missions() -> tuple[int, int]:
            objs = observe()
            return (sum(1 for s in army_slots() if int(objs[s, 10]) == 1),
                    sum(1 for s in army_slots() if int(objs[s, 10]) == 29))

        pick = pick_structure()
        if pick is None:
            print("APROBE_NO_STRUCTURE", flush=True)
            return 3
        slot, ptr, d0 = pick
        print("APROBE_TARGET ptr=0x%x name=%r hp=%d slot=%d "
              "d_army=%.1f army=%d"
              % (ptr, _type_name(base, int(base._objects[slot, 1])),
                 hp_of(ptr), slot, d0, len(army_slots())), flush=True)

        results = {}

        def phase(name: str, kind: str) -> dict:
            ptrs = [int(base._objects[s, 0]) for s in army_slots()]
            if not ptrs:
                print("APROBE_%s no_army" % name, flush=True)
                return {"drop": 0, "lost": True, "army": 0}
            hp0 = hp_of(ptr)
            if kind == "attack-move":
                cx, cy = cell(slot)
                x, y, z = base._cell(cx, cy)
                seq = fs.enqueue_unit_order(
                    NATIVE_ATTACK_MOVE, ptrs, x=x, y=y, z=z,
                    has_coordinates=True)
            else:
                seq = fs.enqueue_unit_order(
                    NATIVE_ATTACK, ptrs, target_object=ptr,
                    has_coordinates=False)
            print("APROBE_%s seq=%s units=%d hp0=%d" % (name, seq, len(ptrs), hp0),
                  flush=True)
            last_seq = seq
            env.step(int(Action.NOOP))
            print("APROBE_%s state=%s" % (name, fs.command_state(last_seq)),
                  flush=True)
            for n in range(1, args.budget + 1):
                # Hold the order in phases B/C; phase A is one click only.
                if kind != "attack-move" and name != "A" and n % 5 == 0:
                    left = [int(base._objects[s, 0]) for s in army_slots()]
                    if left:
                        last_seq = fs.enqueue_unit_order(
                            NATIVE_ATTACK, left, target_object=ptr,
                            has_coordinates=False)
                elif kind == "attack-move" and n % 5 == 0:
                    left = [int(base._objects[s, 0]) for s in army_slots()]
                    if left:
                        cx, cy = cell(slot)
                        x, y, z = base._cell(cx, cy)
                        last_seq = fs.enqueue_unit_order(
                            NATIVE_ATTACK_MOVE, left, x=x, y=y, z=z,
                            has_coordinates=True)
                env.step(int(Action.NOOP))
                if n % args.sample_every == 0 or n == args.budget:
                    hp = hp_of(ptr)
                    dmin, dmed, n_army = distance_to(ptr)
                    m_atk, m_am = attack_missions()
                    st = fs.command_state(last_seq)
                    print("APROBE_%s n=%d hp=%d d_min=%.1f d_med=%.1f "
                          "army=%d m_atk=%d m_am=%d st=%s/%s"
                          % (name, n, hp, dmin, dmed, n_army, m_atk, m_am,
                             st.get("state"), st.get("code")),
                          flush=True)
                    if hp < 0 or n_army == 0:
                        break
            hp1 = hp_of(ptr)
            drop = 0 if hp0 < 0 or hp1 < 0 else hp0 - hp1
            lost = hp1 < 0
            print("APROBE_%s_END hp0=%d hp1=%d drop=%d lost=%s"
                  % (name, hp0, hp1, drop, lost), flush=True)
            return {"drop": drop, "lost": lost, "army": len(army_slots())}

        results["A"] = phase("A", "attack")
        if not results["A"]["lost"] and results["A"]["drop"] <= 0:
            results["B"] = phase("B", "attack")
        else:
            results["B"] = {"drop": 0, "lost": False, "army": 0, "skipped": True}
        if not results["A"]["lost"] and results["A"]["drop"] <= 0 \
                and not results["B"].get("skipped"):
            results["C"] = phase("C", "attack-move")
        else:
            results["C"] = {"drop": 0, "lost": False, "army": 0, "skipped": True}

        print("APROBE_RESULT target=0x%x name=%r a_drop=%d a_lost=%s "
              "b_drop=%d b_lost=%s c_drop=%d c_lost=%s"
              % (ptr, _type_name(base, int(base._objects[slot, 1])),
                 results["A"]["drop"], results["A"]["lost"],
                 results["B"]["drop"], results["B"]["lost"],
                 results["C"]["drop"], results["C"]["lost"]), flush=True)
        return 0
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:  # noqa: BLE001
                pass
        spawn.write_text(original, encoding="latin-1")


if __name__ == "__main__":
    raise SystemExit(main())
