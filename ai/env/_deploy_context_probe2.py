"""Which unit state does a ring DEPLOY press actually need?

opcode 1 is neither untested nor broken: the 2026-10-21 field-diff match saw
``SequenceAnim`` (object offset 0x6C4) go 0 -> 28 in the window around a press,
and match #8 saw the FastState ``deployed`` bit land on exactly the one pointer
that was pressed.  Every press since has failed, and the failures share a
feature the positives do not: in match #8 the soldier was **mid-walk** (mission
2, destination written, cell changing) when the ring entry was drained, while
deployprobe10 pressed ~700 frames after the move order, by which time the
soldier had been stopped by terrain and its mission had fallen back to 5
(Guard).  The 400 teacher presses, both group probes and deploy_ctx1 went out
to soldiers standing in the spawn crowd that would not walk at all -- in
deploy_ctx1 a Move to an open cell eight panels away left the destination word
at (0,0), while SelectObject on the same pointer set the selection bit, so the
pointer and the house are fine and the *order* is what does nothing.

So the variable under test is the unit state at press time, not the opcode and
not the group size.  Steps:

  1. find a soldier that walks, scanning neighbours by their own grid facts
     instead of the adapter's ``_cell_valid`` (that predicate is task #29's
     suspect), and record passability/quick/land_type against moved/refused --
     the reachability samples #29 needs, collected as a side effect;
  2. press DEPLOY while its cell is still changing, read SequenceAnim and the
     deployed bit along a frame timeline, then test both ways back up (toggle
     press, plain Move);
  3. after the walk has ended on its own (mission back to Guard), press the same
     pointer again: this is the state every failed press this session was in.

Each reading prints the whole command slot, so a refused order (state 3 + error
code) is distinguishable from an order that ran and changed nothing, and a
census of every deployable soldier rides along so that the engine's own
``AIAutoDeployFrameDelay`` (rulesmd line 308, which its comment limits to the
AI's Guard GIs) shows up as numerator growth without a press.

One instance, one game, hidden window, no training.  spawn.ini is restored and
the game stopped on the way out.
"""
from __future__ import annotations

import argparse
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

from env.actions import Action  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.faststate import OBJECT_FLAGS  # noqa: E402
from env.native_commander_adapter import NATIVE_DEPLOY, NATIVE_MOVE  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)

SELECTED = OBJECT_FLAGS["selected"]
DEPLOYED = OBJECT_FLAGS["deployed"]
ON_MAP = OBJECT_FLAGS["on_map"]
SEQUENCE_OFFSET = 0x6C4
MODE_WORD, MODE_MISSION = 0, 3
MISSION_NAMES = {2: "Move", 4: "Retreat", 5: "Guard", 11: "AreaGuard",
                 12: "Return", 13: "Stop"}
# YRpp GeneralDefinitions.h: enum class Sequence for a simple deployer.
SEQUENCE_NAMES = {27: "Deploy", 28: "Deployed", 29: "DeployedFire",
                  30: "DeployedIdle", 31: "Undeploy"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--watch", default="2,6,12,24",
                    help="env steps after each press to read at (x frame_skip)")
    ap.add_argument("--route-tries", type=int, default=14,
                    help="max (soldier, direction) pairs to hunt for a walk")
    ap.add_argument("--keep-scanning", action="store_true",
                    help="collect every route sample instead of stopping at the "
                         "first walkable one (task #29's reachability census)")
    ap.add_argument("--no-cleanup", action="store_true")
    args = ap.parse_args()
    watch = [int(v) for v in args.watch.split(",") if v.strip()]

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
        fs = env.fs
        print("CTX2_START instance=%s port=%d" % (args.instance, port),
              flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("CTX2_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2
        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base = bundle["base"]
        base.observe()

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

        def grid():
            try:
                return fs.read_map_grid()
            except Exception:                    # noqa: BLE001
                return None

        G = grid()
        LAYERS = {}
        if isinstance(G, dict):
            for name in ("passability", "quick", "land_type", "cell_height",
                         "level", "overlay_data", "overlay_type",
                         "tiberium_value", "known"):
                plane = G.get(name)
                if plane is not None:
                    LAYERS[name] = np.asarray(plane)

        def facts(cell) -> dict:
            x, y = int(cell[0]), int(cell[1])
            out = {}
            for name, plane in LAYERS.items():
                if 0 <= y < plane.shape[0] and 0 <= x < plane.shape[1]:
                    out[name] = int(plane[y, x])
            return out

        def probe(ptr: int, offset: int, mode: int):
            """One field probe; returns (state_dict, value)."""
            seq = fs.enqueue_field_probe(int(ptr), int(offset), int(mode))
            if not seq:
                return {}, None
            deadline = time.time() + 2.0
            st = {}
            while time.time() < deadline:
                st = fs.command_state(seq) or {}
                if int(st.get("state", 0)) in (2, 3):
                    break
                env.step(int(Action.NOOP))
            val = st.get("reserved0") if int(st.get("state", 0)) == 2 else None
            return st, val

        def state(ptr: int, with_seq: bool = False) -> dict:
            r = row(ptr)
            if r is None:
                return {"gone": True}
            flags = int(r[6])
            out = {"cell": (int(r[3]) // 256, int(r[4]) // 256),
                   "dest": (int(r[7]), int(r[8])),
                   "mission": MISSION_NAMES.get(int(r[10]), int(r[10])),
                   "deployed": bool(flags & DEPLOYED),
                   "selected": bool(flags & SELECTED),
                   "hp": int(r[5]), "flags": flags}
            if with_seq:
                _st, val = probe(ptr, SEQUENCE_OFFSET, MODE_WORD)
                _st2, mis = probe(ptr, 0, MODE_MISSION)
                out["seq"] = SEQUENCE_NAMES.get(val, val)
                out["probe_mission"] = mis
                out["probe_state"] = (_st.get("state"), _st.get("code"))
            return out

        def census(ptrs) -> str:
            live, down = 0, 0
            for p in ptrs:
                r = row(p)
                if r is None or not int(r[6]) & ON_MAP or int(r[5]) <= 0:
                    continue
                live += 1
                down += 1 if int(r[6]) & DEPLOYED else 0
            return "%d/%d down" % (down, live)

        ptrs = []
        for slot in base._deploy_slots:
            ptr = int(base._objects[slot, 0])
            r = row(ptr)
            if r is not None and int(r[6]) & ON_MAP and int(r[5]) > 0:
                ptrs.append(ptr)
        print("CTX2_OBS deployable=%d census=%s grid=%s"
              % (len(ptrs), census(ptrs),
                 sorted(LAYERS) if LAYERS else "none"), flush=True)
        if not ptrs:
            return 3

        def step(n: int) -> None:
            for _ in range(n):
                env.step(int(Action.NOOP))

        def drain(seq, timeout: float = 2.5) -> dict:
            deadline = time.time() + timeout
            st = {}
            while time.time() < deadline:
                st = fs.command_state(seq) or {}
                if int(st.get("state", 0)) in (2, 3):
                    return st
                env.step(int(Action.NOOP))
            return st

        def order(action, obj_ptrs, note, cell=None):
            x = y = z = 0
            if cell is not None:
                x, y, z = int(cell[0]) * 256 + 128, int(cell[1]) * 256 + 128, 0
            seq = fs.enqueue_unit_order(action, list(obj_ptrs), x=x, y=y, z=z,
                                         has_coordinates=cell is not None)
            st = drain(seq)
            print("CTX2_ORDER %s op=%d n=%d slot=%s" %
                  (note, action, len(obj_ptrs),
                  {k: st.get(k) for k in ("state", "code", "action", "arg1",
                                          "x", "y", "reserved0")}), flush=True)
            return st

        # 1. Find a soldier that walks.  The adapter's own _cell_valid is not
        #    used: task #29 exists because that predicate lets through cells the
        #    engine will not path onto.  Every attempt is recorded so the same
        #    run also feeds the reachability calibration.
        attempts = []
        subject, start_cell = None, None
        dirs = [(0, -8), (8, 0), (0, 8), (-8, 0), (-6, -6), (6, 6),
                (6, -6), (-6, 6), (0, -16), (16, 0)]
        for cand in ptrs:
            origin = state(cand)["cell"]
            for dx, dy in dirs:
                if len(attempts) >= args.route_tries:
                    break
                target = (origin[0] + dx, origin[1] + dy)
                f = facts(target)
                order(NATIVE_MOVE, [cand], "route", cell=target)
                moved, mid = False, None
                for _ in range(6):
                    env.step(int(Action.NOOP))
                    mid = state(cand)
                    if mid["cell"] != origin:
                        moved = True
                        break
                attempts.append((f.get("passability"), f.get("quick"),
                                 f.get("land_type"), int(moved)))
                print("CTX2_ROUTE ptr=%#x from=%s to=%s facts=%s moved=%d %s"
                      % (cand, origin, target, f, int(moved),
                         mid if mid else {}), flush=True)
                if moved and mid and mid["mission"] == "Move":
                    if subject is None:
                        subject, start_cell = cand, mid["cell"]
                        if not args.keep_scanning:
                            break
            if subject is not None and not args.keep_scanning:
                break
            if len(attempts) >= args.route_tries:
                break
        if subject is not None and args.keep_scanning:
            print("CTX2_SCAN_ONLY subject=%#x note=while-moving press is "
                  "approximate after a long scan" % subject, flush=True)

        moved_p = sorted({a[0] for a in attempts if a[3]})
        refused_p = sorted({a[0] for a in attempts if not a[3]})
        print("CTX2_MOVE_CENSUS n=%d moved=%d passability moved=%s refused=%s"
              % (len(attempts), sum(a[3] for a in attempts), moved_p,
                 refused_p), flush=True)
        if subject is None:
            print("CTX2_RESULT no_walking_subject attempts=%d" % len(attempts),
                  flush=True)
            return 4

        # 2. Press while the walk is still running -- match #8's condition.
        def press(ptr, note):
            before = state(ptr, with_seq=True)
            st = order(NATIVE_DEPLOY, [ptr], note)
            res = {"note": note, "before": before,
                   "accepted": bool(st.get("state") == 2
                                    and st.get("code") == 0),
                   "marks": []}
            prev = 0
            for w in watch:
                step(w - prev)
                prev = w
                cur = state(ptr, with_seq=True)
                res["marks"].append((w * args.frame_skip, cur))
                print("CTX2_WATCH %s +%dfr %s census=%s"
                      % (note, w * args.frame_skip, cur, census(ptrs)),
                      flush=True)
            res["landed"] = any(m[1].get("deployed") for m in res["marks"])
            res["seqs"] = sorted({str(m[1].get("seq")) for m in res["marks"]})
            return res

        verdict = {}
        walking = press(subject, "while-moving")
        verdict["while-moving"] = walking["landed"]

        # 3. Both ways back up, then the idle state on the same soldier.
        if walking["landed"]:
            step(24)
            order(NATIVE_DEPLOY, [subject], "while-moving-toggle")
            step(24)
            cur = state(subject, with_seq=True)
            verdict["undone-by-toggle"] = not cur["deployed"]
            print("CTX2_UNDO toggle %s census=%s"
                  % (cur, census(ptrs)), flush=True)
            if cur["deployed"]:
                cell = (cur["cell"][0] + 6, cur["cell"][1])
                order(NATIVE_MOVE, [subject], "undeploy-move", cell=cell)
                step(24)
                after = state(subject, with_seq=True)
                verdict["undone-by-move"] = not after["deployed"]
                print("CTX2_UNDO move %s" % after, flush=True)

        # Let the soldier finish (or stall out) on its own, then press in the
        # state every failed press this session used.
        step(30)
        idle = state(subject, with_seq=True)
        print("CTX2_IDLE %s" % idle, flush=True)
        if idle["mission"] != "Move":
            second = press(subject, "idle-after-walk")
            verdict["idle-after-walk"] = second["landed"]
            if second["landed"]:
                step(24)
                order(NATIVE_DEPLOY, [subject], "idle-toggle-back")
                step(24)
                verdict["idle-undone"] = not state(subject)["deployed"]
                print("CTX2_UNDO idle-toggle %s" % state(subject), flush=True)

        # Control: a second soldier nobody ever moved, pressed at the crowd.
        other = next((p for p in ptrs if p != subject), None)
        if other is not None:
            crowd = press(other, "idle-at-crowd")
            verdict["idle-at-crowd"] = crowd["landed"]

        print("CTX2_RESULT %s" % verdict, flush=True)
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
        print("CTX2_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
