"""Per-class MOVE reachability probes -- labels the cells the passability rules disagree on.

``faststate.passable_mask`` was calibrated on 20 probes that produced only three
negative classes, all at ``quick == 0`` (``ai/runs/deploy_ctx4_reach.out.log``).
The whole-map census (``ai/runs/passable_census.out.log``) then showed the new
rule is a *net narrowing* on this map -- 25247 cells under ``quick == 1`` versus
20884 -- and that the removals are exactly the unprobed classes:
``(passability, quick)`` = (2,1) trees/walls and (7,1) OutsideMap, while all 6327
Water cells read ``quick == 1`` and so stay accepted.

This probe orders single GI moves onto cells chosen by ``(passability, quick)``
class and records, per cell, what the engine did:

  accepted = the object's Mission became Move (2) *and* the gap to the target
             shrank -- Mission alone is not enough, a refused order on a soldier
             that was still walking from the previous order reads Move;
  arrived  = its cell equalled the target cell inside the step budget.

Each reading also carries the two masks' verdicts, so the run is a direct
old/new/ground-truth agreement table rather than another histogram.

One instance, one game, hidden window, no training.  spawn.ini is restored and
the game stopped on the way out.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.actions import Action  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.faststate import OBJECT_FLAGS, passable_mask  # noqa: E402
from env.native_commander_adapter import NATIVE_MOVE  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)

ON_MAP = OBJECT_FLAGS["on_map"]
MISSION_NAMES = {2: "Move", 4: "Retreat", 5: "Guard", 11: "AreaGuard",
                 12: "Return", 13: "Stop"}
# Classes to sample, in priority order.  (0,*) and (3,*) are already probe-
# backed; the rest is what the census flipped without evidence.
DEFAULT_CLASSES = "0:1,0:0,2:1,4:1,7:1,3:1,5:0,3:0"
# Classes a chase hop may land on while closing the distance: measured walkable
# on this map, so the approach itself never becomes the reason an order fails.
CORE_WALKABLE = (0, 1, 5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--classes", default=DEFAULT_CLASSES,
                    help="comma list of passability:quick classes to probe")
    ap.add_argument("--radius", type=int, default=9,
                    help="max |dx|,|dy| from the soldier for a candidate cell")
    ap.add_argument("--budget", type=int, default=30,
                    help="env steps to watch each order")
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--chase", action="store_true",
                    help="walk the soldier adjacent to the target first, so a "
                         "refusal means the cell itself, not the path to it")
    ap.add_argument("--chase-hops", type=int, default=12)
    ap.add_argument("--hop-budget", type=int, default=15)
    args = ap.parse_args()
    wanted = set()
    for item in args.classes.split(","):
        p, q = item.split(":")
        wanted.add((int(p), int(q)))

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
        print("PCLASS_START instance=%s port=%d classes=%s"
              % (args.instance, port, sorted(wanted)), flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("PCLASS_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2

        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base = bundle["base"]
        base.observe()
        grid = fs.read_map_grid()
        if not isinstance(grid, dict):
            print("PCLASS_NO_GRID", flush=True)
            return 3
        passability = np.asarray(grid["passability"], dtype=np.uint8)
        quick = np.asarray(grid["quick"], dtype=np.uint8)
        new_mask = passable_mask(grid)
        h, w = passability.shape

        def rows():
            snap = fs.read()
            if snap is None:
                return None
            objects = np.asarray(snap["objects"], dtype=np.uint32)
            return None if objects.size == 0 else objects

        def row(ptr: int):
            objects = rows()
            if objects is None:
                return None
            hits = np.nonzero(objects[:, 0] == np.uint32(ptr))[0]
            return None if hits.size == 0 else objects[int(hits[0])]

        def state(ptr: int) -> dict:
            r = row(ptr)
            if r is None:
                return {"gone": True}
            return {"cell": (int(r[3]) // 256, int(r[4]) // 256),
                    "mission": MISSION_NAMES.get(int(r[10]), int(r[10])),
                    "hp": int(r[5]), "flags": int(r[6])}

        def drain(seq, timeout: float = 3.0) -> dict:
            deadline = time.time() + timeout
            st = {}
            while time.time() < deadline:
                st = fs.command_state(seq) or {}
                if int(st.get("state", 0)) in (2, 3):
                    return st
                env.step(int(Action.NOOP))
            return st

        base.observe()
        soldiers = []
        for slot in base._deploy_slots:
            ptr = int(base._objects[slot, 0])
            r = row(ptr)
            if r is not None and int(r[6]) & ON_MAP and int(r[5]) > 0:
                soldiers.append(ptr)
        print("PCLASS_POOL n=%d" % len(soldiers), flush=True)
        if not soldiers:
            return 4

        used = set()

        def candidates(origin, pv, qv, k):
            """The k closest cells of class (pv, qv) inside the radius box."""
            y0 = max(0, origin[1] - args.radius)
            y1 = min(h, origin[1] + args.radius + 1)
            x0 = max(0, origin[0] - args.radius)
            x1 = min(w, origin[0] + args.radius + 1)
            sub_p = passability[y0:y1, x0:x1]
            sub_q = quick[y0:y1, x0:x1]
            sel = (sub_p == pv) & (sub_q == qv)
            ys, xs = np.nonzero(sel)
            pts = [(int(x0 + x), int(y0 + y)) for x, y in zip(xs, ys)]
            pts = [c for c in pts
                   if c not in used
                   and max(abs(c[0] - origin[0]), abs(c[1] - origin[1])) >= 2]
            pts.sort(key=lambda c: max(abs(c[0] - origin[0]),
                                       abs(c[1] - origin[1])))
            return pts[:k]

        def order_move(ptr, cell):
            seq = fs.enqueue_unit_order(
                NATIVE_MOVE, [ptr], x=int(cell[0]) * 256 + 128,
                y=int(cell[1]) * 256 + 128, z=0, has_coordinates=True)
            return seq, drain(seq)

        def watch(ptr, target, dist0, budget):
            """Step until the soldier reaches target, stalls, or budget ends."""
            best, arrived, mission = dist0, False, None
            for n in range(budget):
                env.step(int(Action.NOOP))
                cur = state(ptr)
                if cur.get("gone"):
                    return best, arrived, "dead"
                mission = cur["mission"]
                d = max(abs(target[0] - cur["cell"][0]),
                        abs(target[1] - cur["cell"][1]))
                if d == 0:
                    return best, True, mission
                best = min(best, d)
                if n > 8 and mission != "Move" and best >= dist0:
                    break
            return best, arrived, mission

        def chase(ptr, target):
            """Close the distance through core-walkable cells, ending adjacent.

            An order refused several panels out only proves the destination is
            unreachable *from there*; standing one panel away and ordering onto
            the cell is what shows whether the cell itself can be entered.
            """
            for _ in range(args.chase_hops):
                cur = state(ptr)
                if cur.get("gone"):
                    return "dead"
                ox, oy = cur["cell"]
                gap = max(abs(target[0] - ox), abs(target[1] - oy))
                if gap <= 1:
                    return "adjacent"
                y0, y1 = max(0, oy - 4), min(h, oy + 5)
                x0, x1 = max(0, ox - 4), min(w, ox + 5)
                sub = passability[y0:y1, x0:x1]
                ys, xs = np.nonzero(np.isin(sub, CORE_WALKABLE))
                opts = [(int(x0 + x), int(y0 + y)) for x, y in zip(xs, ys)]
                opts = [c for c in opts
                        if 1 <= max(abs(c[0] - ox), abs(c[1] - oy)) <= 4
                        and max(abs(c[0] - target[0]),
                                abs(c[1] - target[1])) < gap]
                if not opts:
                    return "stuck gap=%d at=(%d,%d)" % (gap, ox, oy)
                opts.sort(key=lambda c: (max(abs(c[0] - target[0]),
                                             abs(c[1] - target[1])),
                                         max(abs(c[0] - ox), abs(c[1] - oy))))
                hop = opts[0]
                _s, _c = order_move(ptr, hop)
                watch(ptr, hop, max(abs(hop[0] - ox), abs(hop[1] - oy)),
                      args.hop_budget)
            return "hops_exhausted"

        counts = defaultdict(lambda: [0, 0, 0])
        skips = defaultdict(int)
        records = []
        queue = sorted(wanted)
        qi = 0
        guard = 0
        while qi < len(queue) and guard < 200:
            guard += 1
            pv, qv = queue[qi]
            ptr = soldiers[guard % len(soldiers)]
            st = state(ptr)
            if st.get("gone") or st["mission"] != "Guard":
                # Let the previous order finish before reusing this soldier.
                for _ in range(6):
                    env.step(int(Action.NOOP))
                    st = state(ptr)
                if st.get("gone") or st["mission"] != "Guard":
                    continue
            origin = st["cell"]
            cands = candidates(origin, pv, qv, args.per_class)
            if not cands:
                # A class with no cell inside this radius is a positioning
                # problem, not an absent class: dry_heat holds 554 Impassable
                # cells but none near the starting soldiers, and advancing past
                # the class is what left p=6 unprobed.
                on_map = int(((passability == pv) & (quick == qv)).sum())
                skips[(pv, qv)] += 1
                print("PCLASS_SKIP class=%d:%d origin=%s no_candidates "
                      "on_map=%d skips=%d"
                      % (pv, qv, origin, on_map, skips[(pv, qv)]), flush=True)
                if on_map and skips[(pv, qv)] < 4:
                    continue
                qi += 1
                continue
            target = cands[0]
            used.add(target)
            chase_note = ""
            if args.chase:
                chase_note = chase(ptr, target)
                st = state(ptr)
                if st.get("gone"):
                    print("PCLASS_CHASE class=%d:%d to=%s note=%s unit=dead"
                          % (pv, qv, target, chase_note), flush=True)
                    continue
                origin = st["cell"]
            print("PCLASS_CHASE class=%d:%d to=%s note=%s at=%s"
                  % (pv, qv, target, chase_note, origin), flush=True)
            seq, cmd = order_move(ptr, target)
            dist0 = max(abs(target[0] - origin[0]), abs(target[1] - origin[1]))
            best, arrived, mission = watch(ptr, target, dist0, args.budget)
            accepted = bool(mission == "Move" or arrived or best < dist0)
            old_ok = int(quick[target[1], target[0]] == 1)
            new_ok = int(new_mask[target[1], target[0]])
            c = counts[(pv, qv)]
            c[0] += 1
            c[1] += int(accepted)
            c[2] += int(arrived)
            records.append(((pv, qv), int(accepted), old_ok, new_ok))
            print("PCLASS_PROBE class=%d:%d note=%s from=%s to=%s d0=%d best=%d "
                  "arrived=%d accepted=%d mission=%s cell=%s cmd=%s "
                  "old=%d new=%d truth=%d"
                  % (pv, qv, chase_note, origin, target, dist0, best,
                     int(arrived),
                     int(accepted), mission, state(ptr).get("cell"),
                     {k: cmd.get(k) for k in ("state", "code")},
                     old_ok, new_ok, int(accepted)),
                  flush=True)
            if counts[(pv, qv)][0] >= args.per_class:
                qi += 1

        print("PCLASS_SUMMARY class n accepted arrived oldAgree newAgree",
              flush=True)
        for key in sorted(counts):
            n, acc, arr = counts[key]
            rows = [r for r in records if r[0] == key]
            print("PCLASS_ROW class=%d:%d n=%d accepted=%d arrived=%d old=%d "
                  "new=%d"
                  % (key[0], key[1], n, acc, arr,
                     sum(1 for r in rows if r[2] == r[1]),
                     sum(1 for r in rows if r[3] == r[1])), flush=True)
        print("PCLASS_TOTAL n=%d old=%d new=%d"
              % (len(records),
                 sum(1 for r in records if r[2] == r[1]),
                 sum(1 for r in records if r[3] == r[1])), flush=True)
        return 0
    finally:
        if env is not None:
            env.close()
        spawn.write_text(original, encoding="latin-1")
        print("PCLASS_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
