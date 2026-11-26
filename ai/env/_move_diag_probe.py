"""Which link breaks between a click order and a unit actually moving?

env5 2026-10-23 (siege_direct): the Construction Yard sat at a passable,
order-acceptable cell (44,44), ATTACK_MOVE was enqueued (seq=10, state 2,
code 0), the army had 14 mobile units -- and d_min to the yard stayed 39.1
for all 300 decisions while e_bld grew 7 -> 11.  probe2 on 2026-10-22 moved
the same size army with the same call.  So either the group order is dropped
as a whole, the units are individually immobile in this opening, or the
destination is unreachable and the engine silently keeps them home.

One game, three short phases, 30 decisions each:

  A  whole army  ATTACK_MOVE -> a passable cell 6 cells away
  B  one unit    MOVE        -> the same cell
  C  whole army  ATTACK_MOVE -> the enemy Construction Yard cell

Displacement is measured from each unit's own start cell, so a phase that
does nothing is distinguishable from one that walks and comes back.  If A
moves and C does not, the order channel is fine and the fault is the
destination (path/terrain).  If B moves and A does not, the group call is
the fault.  If neither moves, the units themselves refuse orders.

One instance, one game, no training; spawn.ini restored on the way out.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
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
from env.native_commander_adapter import (NATIVE_ATTACK_MOVE,  # noqa: E402
                                          NATIVE_MOVE, OBJECT_IN_LIMBO,
                                          OBJECT_IS_BUILDING)
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,
                                        run_opening)  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env5")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--phase-steps", type=int, default=30)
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
        print("M0_START instance=%s port=%d" % (args.instance, port),
              flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("M0_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2

        base = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))["base"]
        base.observe()

        def cell(slot: int) -> tuple[int, int]:
            o = np.asarray(base._objects, dtype=np.uint32)[slot]
            return (int(o[3]) // 256, int(o[4]) // 256)

        def army() -> list[int]:
            return [s for s in _combat_slots(base)
                    if int(base._objects[s, 6]) & 1]

        ids = army()
        print("M1_ARMY n=%d" % len(ids), flush=True)
        for s in ids:
            o = np.asarray(base._objects, dtype=np.uint32)[s]
            print("M1_UNIT slot=%d name=%r mission=%d flags=0x%x cell=%s"
                  % (s, _type_name(base, int(o[1])), int(o[10]), int(o[6]),
                     cell(s)), flush=True)
        if not ids:
            return 3
        start = {s: cell(s) for s in ids}
        cx = sum(c[0] for c in start.values()) / len(start)
        cy = sum(c[1] for c in start.values()) / len(start)

        def moved(n0: dict) -> int:
            return sum(1 for s in n0 if cell(s) != n0[s])

        def missions() -> dict:
            o = np.asarray(base._objects, dtype=np.uint32)
            return dict(Counter(int(o[s, 10]) for s in ids
                                if int(o[s, 6]) & 1))

        def send(action: int, units: list[int], tx: int, ty: int):
            x, y, z = base._cell(tx, ty)
            return fs.enqueue_unit_order(
                action, [int(base._objects[s, 0]) for s in units],
                x=x, y=y, z=z, has_coordinates=True)

        def phase(tag: str, action: int, units: list[int],
                  tx: int, ty: int, n0: dict):
            seq = send(action, units, tx, ty)
            print("%s_ORDER seq=%s n=%d cell=(%d,%d) ok=%s passable=%s"
                  % (tag, seq, len(units), tx, ty,
                     base._order_cell_ok((tx, ty)),
                     None if base._passable is None else
                     bool(base._passable[ty, tx])), flush=True)
            for i in range(1, args.phase_steps + 1):
                base.observe()
                env.step(int(Action.NOOP))
                if i % 5 == 0 or i == args.phase_steps:
                    base.observe()
                    dmin = min(((cell(s)[0] - tx) ** 2
                                + (cell(s)[1] - ty) ** 2) ** 0.5
                               for s in units)
                    st = fs.command_state(seq)
                    print("%s i=%d d_min=%.1f moved=%d/%d missions=%s st=%s/%s"
                          % (tag, i, dmin, moved(n0), len(n0),
                             missions(), st.get("state"), st.get("code")),
                          flush=True)

        # A: a cell 6 east of the army centroid, nudged to the first passable
        # one in a small ring.
        wx = wy = None
        for r in range(6, 14):
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    tx, ty = int(cx) + r + dx, int(cy) + dy
                    if (base._passable is not None
                            and 0 <= ty < base._passable.shape[0]
                            and 0 <= tx < base._passable.shape[1]
                            and base._passable[ty, tx]):
                        wx, wy = tx, ty
                        break
                if wx is not None:
                    break
            if wx is not None:
                break
        if wx is None:
            print("M2_NO_WAYPOINT", flush=True)
            return 4
        phase("M2_A", NATIVE_ATTACK_MOVE, ids, wx, wy, start)
        phase("M3_B", NATIVE_MOVE, [ids[0]], wx, wy,
              {ids[0]: cell(ids[0])})

        objs = np.asarray(base._objects, dtype=np.uint32)
        blds = [s for s in _enemy_targets(base)
                if int(objs[s, 6]) & OBJECT_IS_BUILDING
                and not int(objs[s, 6]) & OBJECT_IN_LIMBO]
        yards = [s for s in blds
                 if "construction yard" in _type_name(base, int(objs[s, 1]))]
        target = yards[0] if yards else (
            min(blds, key=lambda s: (cell(s)[0] - cx) ** 2
                + (cell(s)[1] - cy) ** 2) if blds else None)
        if target is None:
            print("M4_NO_STRUCTURE", flush=True)
            return 5
        tx, ty = cell(target)
        print("M4_TARGET name=%r hp=%d cell=(%d,%d)"
              % (_type_name(base, int(objs[target, 1])),
                 int(objs[target, 5]), tx, ty), flush=True)
        phase("M5_C", NATIVE_ATTACK_MOVE, ids, tx, ty, start)
        for s in ids:
            print("M6_END slot=%d name=%r cell=%s start=%s"
                  % (s, _type_name(base, int(
                      np.asarray(base._objects, dtype=np.uint32)[s, 1])),
                     cell(s), start[s]), flush=True)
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
