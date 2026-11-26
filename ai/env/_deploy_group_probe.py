"""In-game check: what does a ring DEPLOY order need before the bit lands?

Match #8 (2026-10-21) recorded a single-pointer press flipping ``deployed`` in
about twelve frames.  A teacher-driven match then pressed the same opcode on ten
pointers per decision, with a 320-frame settle window, and never saw the bit set
once -- on soldiers that were still standing in the spawn crowd.  A deployed GI
needs its own ground, so this probe separates the two explanations in one match:
press at the spawn point, press on one soldier that has demonstrably walked out,
then press the whole group once it has spread.

One instance, one game, hidden window, no training.  ``--instance`` picks the
directory; spawn.ini is restored and the game stopped on the way out.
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
from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode)
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.native_commander_adapter import (NATIVE_DEPLOY, OBJECT_DEPLOYED,  # noqa: E402
                                          OBJECT_ON_MAP)
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)


def rows_by_pointer(fs, ptrs) -> dict[int, np.ndarray]:
    snap = fs.read()
    if snap is None:
        return {}
    objects = np.asarray(snap.get("objects"), dtype=np.uint32)
    if objects.size == 0:
        return {}
    out = {}
    for ptr in ptrs:
        hits = np.nonzero(objects[:, 0] == np.uint32(ptr))[0]
        if hits.size:
            out[int(ptr)] = objects[int(hits[0])]
    return out


def deploy_state(fs, ptrs) -> dict[int, int]:
    """pointer -> deployed bit, with -1 for a pointer no longer on the map."""
    rows = rows_by_pointer(fs, ptrs)
    out = {}
    for ptr in ptrs:
        row = rows.get(int(ptr))
        if row is None or not int(row[6]) & OBJECT_ON_MAP or int(row[5]) <= 0:
            out[int(ptr)] = -1
        else:
            out[int(ptr)] = 1 if int(row[6]) & OBJECT_DEPLOYED else 0
    return out


def summary(before: dict[int, int], after: dict[int, int]) -> str:
    down = sum(1 for ptr, bit in after.items() if bit == 1)
    up = sum(1 for ptr, bit in after.items()
             if bit == 0 and before.get(ptr, 0) == 1)
    gone = sum(1 for bit in after.values() if bit < 0)
    return "n=%d down=%d stood_up=%d lost=%d" % (len(after), down, up, gone)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--settle-steps", type=int, default=12,
                    help="env steps (frame_skip each) to wait after a press")
    ap.add_argument("--no-cleanup", action="store_true")
    args = ap.parse_args()

    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    scenario = set_units(original, args.units)
    scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
    scenario = set_key(scenario, "AIDifficulty", str(args.ai_difficulty))
    scenario = set_handicap(scenario, args.handicap)
    spawn.write_text(scenario, encoding="latin-1")

    env = None
    try:
        env = RA2Env(port=port, game_dir=str(inst), frame_skip=args.frame_skip,
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        print("GROUP_DEPLOY_START instance=%s port=%d" % (args.instance, port),
              flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("GROUP_DEPLOY_OPENING ok=%d steps=%d info=%s"
              % (int(ok), steps, {k: str(v)[:40] for k, v in info.items()}),
              flush=True)
        if not ok:
            return 2
        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base = bundle["base"]
        base.observe()
        type_names = {int(it.pointer_self): it.name
                      for it in bundle["items"].values()}

        def live_deployable() -> list[int]:
            base.observe()
            rows = rows_by_pointer(
                env.fs, [int(base._objects[s, 0]) for s in base._deploy_slots])
            out = []
            for slot in base._deploy_slots:
                ptr = int(base._objects[slot, 0])
                row = rows.get(ptr)
                if row is not None and int(row[6]) & OBJECT_ON_MAP \
                        and int(row[5]) > 0:
                    out.append(ptr)
            return out

        def step(n: int) -> None:
            for _ in range(n):
                env.step(int(Action.NOOP))

        def press(ptrs, note: str) -> dict[int, int]:
            before = deploy_state(env.fs, ptrs)
            if not ptrs:
                return before
            seq = env.fs.enqueue_unit_order(
                NATIVE_DEPLOY, list(ptrs), has_coordinates=False)
            step(args.settle_steps)
            after = deploy_state(env.fs, ptrs)
            print("GROUP_DEPLOY %s sent=%d ring=%s before=%s after=%s -> %s"
                  % (note, len(ptrs), env.fs.command_state(seq),
                     sorted(before.values()), sorted(after.values()),
                     summary(before, after)), flush=True)
            return after

        ptrs = live_deployable()
        print("GROUP_DEPLOY OBS deployable=%d types=%s"
              % (len(ptrs), sorted({type_names.get(
                  int(base._objects[s, 1]), "?") for s in base._deploy_slots})),
              flush=True)
        if len(ptrs) < 2:
            print("GROUP_DEPLOY_RESULT too_few_units=%d" % len(ptrs), flush=True)
            return 3

        verdict = {}

        def cell_of(ptr):
            row = rows_by_pointer(env.fs, [ptr]).get(ptr)
            if row is None:
                return None
            return (int(row[3]) // 256, int(row[4]) // 256)

        def open_cell(origin, radius):
            """A passable cell ``radius`` away from ``origin``, base-ward tie
            break not needed here: the point is to leave the spawn crowd."""
            ox, oy = origin
            for dx, dy in ((radius, 0), (0, radius), (-radius, 0), (0, -radius),
                           (radius, radius), (-radius, -radius)):
                cell = (ox + dx, oy + dy)
                if base._cell_valid(cell):
                    return cell
            return None

        def move_to(ptr, cell, note):
            slot = None
            base.observe()
            for cand in base._mobile_slots:
                if int(base._objects[cand, 0]) == ptr:
                    slot = int(cand)
            if slot is None:
                print("GROUP_DEPLOY %s skip: slot not mobile" % note, flush=True)
                return False
            origin = cell_of(ptr)
            res = base.translate(
                CommanderAction(mode=CommandMode.MOVE, group=GroupMode.SLOT,
                                unit_slot=slot, target_x=int(cell[0]),
                                target_y=int(cell[1])),
                generation=base.generation)
            for _ in range(args.settle_steps * 3):
                env.step(int(Action.NOOP))
                cur = cell_of(ptr)
                if cur is not None and cur != origin:
                    print("GROUP_DEPLOY %s move=%s from=%s to=%s"
                          % (note, res.get("ok"), origin, cur), flush=True)
                    return True
            print("GROUP_DEPLOY %s move=%s NOT_RELOCATED from=%s now=%s"
                  % (note, res.get("ok"), origin, cell_of(ptr)), flush=True)
            return False

        # A: the control that match #8 recorded as a success, replayed where the
        # eight starting soldiers are still standing on each other.  A deployed
        # GI needs its own ground, so a press at the spawn crowd can be refused
        # for a reason that has nothing to do with the opcode.
        subject = ptrs[0]
        after = press([subject], "at-spawn")
        verdict["at-spawn"] = bool(after.get(subject) == 1)
        if verdict["at-spawn"]:
            press([subject], "at-spawn-toggle-back")

        # B: same press on one soldier that has demonstrably walked somewhere.
        cell = open_cell(cell_of(subject), 8)
        if cell is not None and move_to(subject, cell, "walk-out"):
            after = press([subject], "isolated")
            verdict["isolated"] = bool(after.get(subject) == 1)
            if verdict["isolated"]:
                undo = press([subject], "isolated-toggle-back")
                verdict["isolated-reversible"] = bool(
                    undo.get(subject) == 0)

        # C: the shipped group path, once the whole squad has ground.
        base.observe()
        origin = cell_of(ptrs[0])
        cell = open_cell(origin, 12) if origin else None
        group_moved = False
        if cell is not None:
            res = base.translate(
                CommanderAction(mode=CommandMode.MOVE,
                                group=GroupMode.INFANTRY,
                                target_x=int(cell[0]), target_y=int(cell[1])),
                generation=base.generation)
            for _ in range(args.settle_steps * 4):
                env.step(int(Action.NOOP))
                if cell_of(ptrs[0]) != origin:
                    group_moved = True
                    break
            print("GROUP_DEPLOY group-walk ok=%s target=%s moved=%d"
                  % (res.get("ok"), cell, int(group_moved)), flush=True)
        if group_moved:
            after = press(ptrs, "group")
            verdict["group"] = sum(1 for bit in after.values() if bit == 1)
            if verdict["group"]:
                undo = press(ptrs, "group-toggle-back")
                verdict["group-reversible"] = sum(
                    1 for bit in undo.values() if bit == 0)

        print("GROUP_DEPLOY_RESULT %s" % verdict, flush=True)
        return 0
    finally:
        if env is not None and not args.no_cleanup:
            try:
                if getattr(env, "fs", None) is not None:
                    env.fs.close()
            except BaseException:
                pass
            from env.game_manager import kill_by_dir
            kill_by_dir(inst)
        spawn.write_text(original, encoding="latin-1")
        print("GROUP_DEPLOY_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
