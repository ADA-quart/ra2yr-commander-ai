"""Can our army damage an enemy structure once it is actually in contact?

Probe 1 (env5, dry_heat) answered the command question and left the damage one
open: one ATTACK click on the nearest enemy structure was accepted by the ring
(state=OK), four units took Mission_Attack and closed from 64 to 7.8 cells --
and the structure's health sat at 1000 for the whole 400-step phase while the
strike force died.  Sampling every 50 steps was too coarse to tell a unit that
never reached weapon range from a unit that reached it and could not fire.

This probe takes the same army and attack-moves it onto the nearest enemy
structure's cell, re-issuing every 10 decisions, and samples every 5:

  d_min   distance from the nearest own unit to the target structure
  hp      the target's health (max-HP value if it never fires)
  army    own combat units standing
  e_units enemy mobile objects alive
  e_bld   enemy structures standing

A drop in ``hp`` while ``d_min`` is inside weapon range (Grizzly 5.0, GI 4.0
cells) means the damage path works and the loss is strategic.  Flat hp with
``d_min`` <= 3 for a full 100 decisions means structures cannot be hurt through
this command path at all -- which no amount of targeting or production work can
fix.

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
                                          OBJECT_IN_LIMBO, OBJECT_IS_BUILDING)
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import build_bundle, resolve_instance, run_opening  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env5")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--sample-every", type=int, default=5)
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
        print("A2_START instance=%s port=%d" % (args.instance, port), flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("A2_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2

        base = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))["base"]
        base.observe()
        objs = np.asarray(base._objects, dtype=np.uint32)
        enemies = _enemy_targets(base)
        blds = [s for s in enemies
                if int(objs[s, 6]) & OBJECT_IS_BUILDING
                and not int(objs[s, 6]) & OBJECT_IN_LIMBO]
        if not blds:
            print("A2_NO_STRUCTURE", flush=True)
            return 3

        def cell(slot: int) -> tuple[float, float]:
            o = np.asarray(base._objects, dtype=np.uint32)[slot]
            return (int(o[3]) / 256.0, int(o[4]) / 256.0)

        def army() -> list[int]:
            return [s for s in _combat_slots(base)
                    if int(base._objects[s, 6]) & 1]

        ax = np.mean([cell(s)[0] for s in army()])
        ay = np.mean([cell(s)[1] for s in army()])
        # 2026-10-23 siege probe: the teacher's 4-arm test fired 97-202
        # `siege-yard` orders per game and the army still sat 3-10 cells from
        # its own base while `enemy_bld_hp` only rose.  probe2 proved that an
        # attack-move on the *nearest* structure does move units and does
        # damage; this one aims the same way at the Construction Yard itself,
        # which is what the siege branch targets, and prints the resolved cell
        # and whether the adapter would accept an order there.
        yards = [s for s in blds
                 if "construction yard" in _type_name(
                     base, int(base._objects[s, 1]))]
        print("A3_YARD n_yard=%d cells=%s"
              % (len(yards), [cell(s) for s in yards]), flush=True)
        target = (min(yards, key=lambda s: (cell(s)[0] - ax) ** 2
                      + (cell(s)[1] - ay) ** 2)
                  if yards else
                  min(blds, key=lambda s: (cell(s)[0] - ax) ** 2
                      + (cell(s)[1] - ay) ** 2))
        ptr = int(np.asarray(base._objects, dtype=np.uint32)[target, 0])
        tx, ty = cell(target)
        print("A3_TARGET ptr=0x%x name=%r hp=%d d_army=%.1f cell=(%.0f,%.0f) "
              "order_cell_ok=%s passable=%s"
              % (ptr, _type_name(base, int(base._objects[target, 1])),
                 int(base._objects[target, 5]),
                 ((tx - ax) ** 2 + (ty - ay) ** 2) ** 0.5, tx, ty,
                 base._order_cell_ok((int(tx), int(ty))),
                 None if base._passable is None else
                 bool(base._passable[int(ty), int(tx)])
                 if (0 <= int(ty) < base._passable.shape[0]
                     and 0 <= int(tx) < base._passable.shape[1]) else "oob"),
              flush=True)

        def target_hp() -> int:
            o = np.asarray(base._objects, dtype=np.uint32)
            hit = np.nonzero(o[:, 0] == np.uint32(ptr))[0]
            return -1 if hit.size == 0 else int(o[int(hit[0]), 5])

        def stats() -> tuple[float, int, int, int, int]:
            o = np.asarray(base._objects, dtype=np.uint32)
            mine = army()
            dmin = -1.0
            if mine:
                dmin = min(((cell(s)[0] - tx) ** 2
                            + (cell(s)[1] - ty) ** 2) ** 0.5 for s in mine)
            ens = _enemy_targets(base)
            e_units = sum(1 for s in ens
                          if not int(o[s, 6]) & OBJECT_IS_BUILDING)
            e_bld = sum(1 for s in ens
                        if int(o[s, 6]) & OBJECT_IS_BUILDING)
            m_atk = sum(1 for s in mine if int(o[s, 10]) == 1)
            return dmin, len(mine), e_units, e_bld, m_atk

        x, y, z = base._cell(tx, ty)
        seq = fs.enqueue_unit_order(NATIVE_ATTACK_MOVE,
                                    [int(base._objects[s, 0]) for s in army()],
                                    x=x, y=y, z=z, has_coordinates=True)
        print("A2_ORDER seq=%s cell=(%.0f,%.0f)" % (seq, tx, ty), flush=True)
        hit_range = False
        min_seen, hp_at_min = 1.0e9, -1
        for n in range(1, args.budget + 1):
            # Fresh slots before re-issuing; the SHM snapshot the adapter holds
            # is only rewritten by observe() (probe 1 sampled it every step).
            base.observe()
            if n % 10 == 0:
                mine = [int(base._objects[s, 0]) for s in army()]
                if mine:
                    fs.enqueue_unit_order(NATIVE_ATTACK_MOVE, mine,
                                          x=x, y=y, z=z,
                                          has_coordinates=True)
                if target_hp() < 0:
                    # The target left the fair view; retarget the nearest
                    # structure that is still visible.
                    o = np.asarray(base._objects, dtype=np.uint32)
                    vis = [s for s in _enemy_targets(base)
                           if int(o[s, 6]) & OBJECT_IS_BUILDING
                           and not int(o[s, 6]) & OBJECT_IN_LIMBO]
                    if vis and mine:
                        target = min(vis, key=lambda s: min(
                            (cell(s)[0] - cell(m)[0]) ** 2
                            + (cell(s)[1] - cell(m)[1]) ** 2 for m in mine))
                        ptr = int(np.asarray(base._objects, dtype=np.uint32)[
                            target, 0])
                        tx, ty = cell(target)
                        x, y, z = base._cell(tx, ty)
                        print("A2_RETARGET ptr=0x%x name=%r hp=%d"
                              % (ptr, _type_name(
                                  base, int(base._objects[target, 1])),
                                 target_hp()), flush=True)
            env.step(int(Action.NOOP))
            if n % args.sample_every == 0 or n == args.budget:
                base.observe()
                hp = target_hp()
                dmin, n_army, e_units, e_bld, m_atk = stats()
                if 0.0 <= dmin < min_seen:
                    min_seen, hp_at_min = dmin, hp
                print("A2 n=%d hp=%d d_min=%.1f army=%d e_units=%d e_bld=%d "
                      "m_atk=%d st=%s/%s"
                      % (n, hp, dmin, n_army, e_units, e_bld, m_atk,
                         fs.command_state(seq).get("state"),
                         fs.command_state(seq).get("code")), flush=True)
                if dmin >= 0.0 and dmin <= 5.0:
                    hit_range = True
        base.observe()
        print("A2_RESULT min_d=%.1f hp_at_min=%d final_hp=%d in_range=%s"
              % (min_seen, hp_at_min, target_hp(), hit_range), flush=True)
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
