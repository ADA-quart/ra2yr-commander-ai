"""Which aiming rule does the engine accept for a far building?

Chained results on env5 today:
  move_diag  a group ATTACK_MOVE to a cell 3 away moved 14/14 (mission 2);
             the same call to the enemy yard cell (44,43) was accepted and
             dropped within 5 decisions, every unit back in Guard.
  reach      terrain BFS reaches every passable cell (5294/5294), the yard is
             reachable, its four neighbours are passable, and blocking our
             own five buildings does not cut it off (5251 cells).  So the
             destination is not disconnected and we are not walled in -- the
             only remaining difference is that the clicked cell sits inside
             the 3x3 yard footprint.

This probe runs four 25-decision phases against the same yard, in one game,
each ordered on the current army:

  A1  ATTACK_MOVE -> a passable cell 2 east of the yard centre (46,43)
  A2  ATTACK_MOVE -> the yard centre cell           (44,43)
  A3  ATTACK_MOVE -> the cell of the nearest other enemy building
  A4  MOVE        -> the yard centre cell

Each phase starts from wherever the previous one left the army, so a phase
that moves is evidence the rule is accepted even when the yard is 40 cells
away.  If A1 moves and A2 does not, the fix is to aim at a footprint-free
neighbour; if A3 moves and A1/A2 do not, aim at buildings that are not the
target; if nothing but A1 moves, the yard is special.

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
    ap.add_argument("--phase-steps", type=int, default=25)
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
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("P0_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2
        base = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))["base"]
        base.observe()
        mask = np.asarray(base._passable).astype(bool)

        def obj() -> np.ndarray:
            return np.asarray(base._objects, dtype=np.uint32)

        def cell(slot: int) -> tuple[int, int]:
            o = obj()[slot]
            return (int(o[3]) // 256, int(o[4]) // 256)

        def army() -> list[int]:
            return [s for s in _combat_slots(base)
                    if int(obj()[s, 6]) & 1]

        ids = army()
        if not ids:
            print("P1_NO_ARMY", flush=True)
            return 3
        cx = sum(cell(s)[0] for s in ids) / len(ids)
        cy = sum(cell(s)[1] for s in ids) / len(ids)
        print("P1_ARMY n=%d centroid=(%.1f,%.1f)" % (len(ids), cx, cy),
              flush=True)

        blds = [s for s in _enemy_targets(base)
                if int(obj()[s, 6]) & OBJECT_IS_BUILDING
                and not int(obj()[s, 6]) & OBJECT_IN_LIMBO]
        yards = [s for s in blds
                 if "construction yard" in _type_name(base, int(obj()[s, 1]))]
        yard = min(yards, key=lambda s: (cell(s)[0] - cx) ** 2
                   + (cell(s)[1] - cy) ** 2) if yards else None
        if yard is None:
            print("P2_NO_YARD", flush=True)
            return 4
        yx, yy = cell(yard)
        print("P2_YARD cell=(%d,%d)" % (yx, yy), flush=True)

        others = [s for s in blds if s != yard]
        near = min(others, key=lambda s: (cell(s)[0] - cx) ** 2
                   + (cell(s)[1] - cy) ** 2) if others else None
        if near is not None:
            print("P2_NEAR name=%r cell=%s hp=%d"
                  % (_type_name(base, int(obj()[near, 1])), cell(near),
                     int(obj()[near, 5])), flush=True)

        def send(action: int, units: list[int], tx: int, ty: int):
            x, y, z = base._cell(tx, ty)
            return fs.enqueue_unit_order(
                action, [int(obj()[s, 0]) for s in units],
                x=x, y=y, z=z, has_coordinates=True)

        def phase(tag: str, action: int, tx: int, ty: int, label: str):
            units = army()
            if not units:
                print("%s no_units" % tag, flush=True)
                return
            p0 = {s: cell(s) for s in units}
            seq = send(action, units, tx, ty)
            print("%s_ORDER seq=%s n=%d cell=(%d,%d) ok=%s passable=%s %s"
                  % (tag, seq, len(units), tx, ty,
                     base._order_cell_ok((tx, ty)), bool(mask[ty, tx]),
                     label), flush=True)
            for i in range(1, args.phase_steps + 1):
                base.observe()
                env.step(int(Action.NOOP))
                if i % 5 == 0 or i == args.phase_steps:
                    base.observe()
                    cur = army()
                    dmin = min(((cell(s)[0] - tx) ** 2
                                + (cell(s)[1] - ty) ** 2) ** 0.5
                               for s in cur) if cur else -1.0
                    moved = sum(1 for s in p0 if s in cur and cell(s) != p0[s])
                    mis = dict(Counter(int(obj()[s, 10]) for s in cur))
                    st = fs.command_state(seq)
                    print("%s i=%d d_min=%.1f moved=%d/%d missions=%s "
                          "st=%s/%s" % (tag, i, dmin, moved, len(p0), mis,
                                        st.get("state"), st.get("code")),
                          flush=True)

        # A passable neighbour 2 cells east of the yard, else search a small
        # ring for any passable footprint-free cell.
        nx = ny = None
        for r in range(2, 6):
            for dx, dy in ((r, 0), (0, r), (-r, 0), (0, -r),
                           (r, r), (r, -r), (-r, r), (-r, -r)):
                tx, ty = yx + dx, yy + dy
                if (0 <= ty < mask.shape[0] and 0 <= tx < mask.shape[1]
                        and mask[ty, tx]):
                    nx, ny = tx, ty
                    break
            if nx is not None:
                break
        if nx is None:
            print("P3_NO_NEIGHBOUR", flush=True)
            return 5
        phase("P3_A1", NATIVE_ATTACK_MOVE, nx, ny, "neighbour cell")
        phase("P4_A2", NATIVE_ATTACK_MOVE, yx, yy, "yard centre")
        if near is not None:
            nx2, ny2 = cell(near)
            phase("P5_A3", NATIVE_ATTACK_MOVE, nx2, ny2, "nearest other bld")
        phase("P6_A4", NATIVE_MOVE, yx, yy, "plain MOVE to yard centre")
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
