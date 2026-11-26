"""Is the enemy Construction Yard reachable from our army, and by what?

move_diag (env5 2026-10-23) settled two things: a group ATTACK_MOVE to a cell
3 cells away moved 14/14 units (mission 2 for ~15 decisions), while the same
call to the enemy yard cell (44,43) was accepted and dropped within 5
decisions with every unit still in Guard.  So the click path works and the
yard destination is refused by the engine.  Two readings remain:

  terrain   the yard sits in a different passable component (island/river)
  self-wall our own buildings and static defence enclose the army's start
            area, so every path out is blocked by our own footprint

This probe launches one game, does the opening, and answers both offline on
the live mask: a 4-connected flood fill over ``base._passable`` from the army
centroid, first terrain-only and then with own building footprints blocked.
It also prints an ASCII crop of the two ends and the straight line between
them, with own buildings and the army marked, so the next fix can be read off
the picture instead of guessed.

No orders are issued after the opening.  spawn.ini is restored on the way out.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import deque
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.commander_teacher import _combat_slots, _enemy_targets, _type_name  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.native_commander_adapter import (OBJECT_IN_LIMBO,  # noqa: E402
                                          OBJECT_IS_BUILDING)
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,
                                        run_opening)  # noqa: E402


def flood(passable: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    h, w = passable.shape
    seen = np.zeros((h, w), dtype=bool)
    sx, sy = start
    if not (0 <= sy < h and 0 <= sx < w and passable[sy, sx]):
        return seen
    q = deque([(sx, sy)])
    seen[sy, sx] = True
    while q:
        x, y = q.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < w and 0 <= ny < h and passable[ny, nx] \
                    and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((nx, ny))
    return seen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env5")
    ap.add_argument("--units", type=int, default=8)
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
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("R0_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2
        base = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))["base"]
        base.observe()
        mask = base._passable
        print("R1_MASK shape=%s dtype=%s values=%s"
              % (mask.shape, mask.dtype,
                 dict(zip(*np.unique(np.asarray(mask).astype(int),
                                      return_counts=True)))),
              flush=True)

        obj = np.asarray(base._objects, dtype=np.uint32)
        own = [i for i in range(len(obj))
               if int(obj[i, 6]) & 1 and int(obj[i, 2]) == int(base._own_house)
               and not int(obj[i, 6]) & OBJECT_IN_LIMBO]
        own_b = [i for i in own if int(obj[i, 6]) & OBJECT_IS_BUILDING]
        army = [s for s in _combat_slots(base) if int(obj[s, 6]) & 1]

        def cell(i: int) -> tuple[int, int]:
            return (int(obj[i, 3]) // 256, int(obj[i, 4]) // 256)

        print("R2_OWN_BLD n=%d" % len(own_b), flush=True)
        for i in own_b:
            print("R2_BLD name=%r cell=%s" % (_type_name(base, int(obj[i, 1])),
                                              cell(i)), flush=True)
        if not army:
            print("R3_NO_ARMY", flush=True)
            return 3
        ax = sum(cell(s)[0] for s in army) / len(army)
        ay = sum(cell(s)[1] for s in army) / len(army)
        start = (int(ax), int(ay))
        print("R3_ARMY n=%d centroid=%s" % (len(army), start), flush=True)

        blds = [s for s in _enemy_targets(base)
                if int(obj[s, 6]) & OBJECT_IS_BUILDING
                and not int(obj[s, 6]) & OBJECT_IN_LIMBO]
        yards = [s for s in blds
                 if "construction yard" in _type_name(base, int(obj[s, 1]))]
        target = yards[0] if yards else (
            min(blds, key=lambda s: (cell(s)[0] - ax) ** 2
                + (cell(s)[1] - ay) ** 2) if blds else None)
        if target is None:
            print("R4_NO_TARGET", flush=True)
            return 4
        tx, ty = cell(target)
        print("R4_TARGET name=%r cell=(%d,%d)"
              % (_type_name(base, int(obj[target, 1])), tx, ty), flush=True)

        walk = np.asarray(mask).astype(bool)
        seen = flood(walk, start)
        print("R5_TERRAIN reachable_cells=%d yard_reachable=%s start_passable=%s"
              % (int(seen.sum()), bool(seen[ty, tx]) if (
                  0 <= ty < walk.shape[0] and 0 <= tx < walk.shape[1]) else "oob",
                 bool(walk[start[1], start[0]])
                 if (0 <= start[1] < walk.shape[0]
                     and 0 <= start[0] < walk.shape[1]) else "oob"), flush=True)

        blocked = walk.copy()
        for i in own_b:
            bx, by = cell(i)
            blocked[max(0, by - 1):by + 2, max(0, bx - 1):bx + 2] = False
        seen_b = flood(blocked, start)
        print("R6_WITH_OWN_BLD reachable_cells=%d yard_reachable=%s"
              % (int(seen_b.sum()), bool(seen_b[ty, tx])
                 if (0 <= ty < blocked.shape[0]
                     and 0 <= tx < blocked.shape[1]) else "oob"), flush=True)
        print("R6_NEIGHBORS yard_n="
              + str([(dx, dy, bool(walk[ty + dy, tx + dx])
                      if (0 <= ty + dy < walk.shape[0]
                          and 0 <= tx + dx < walk.shape[1]) else "oob")
                     for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]),
              flush=True)

        def crop(tag: str, cx: int, cy: int, rx: int, ry: int) -> None:
            print("%s crop x=%d..%d y=%d..%d"
                  % (tag, cx - rx, cx + rx, cy - ry, cy + ry), flush=True)
            marks = {}
            for i in own_b:
                marks[cell(i)] = "B"
            for s in army:
                marks[cell(s)] = "A"
            marks[(tx, ty)] = "Y"
            for y in range(cy - ry, cy + ry + 1):
                if not (0 <= y < walk.shape[0]):
                    continue
                row = []
                for x in range(cx - rx, cx + rx + 1):
                    if not (0 <= x < walk.shape[1]):
                        row.append(" ")
                        continue
                    ch = "." if walk[y, x] else "#"
                    row.append(marks.get((x, y), ch))
                print("%s y=%3d %s" % (tag, y, "".join(row)), flush=True)

        crop("R7_BASE", start[0], start[1], 16, 10)
        crop("R8_YARD", tx, ty, 16, 10)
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
