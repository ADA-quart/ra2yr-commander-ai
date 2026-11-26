"""In-game check: does a ring ``UNIT_ACTION_DEPLOY`` really deploy a unit?

The offline suites prove the mask opens and the opcode is 1.  This probe is the
one real match that answers the rest: the engine accepts the command, the
snapshot's ``deployed`` bit flips, and what it takes to flip it back -- measured
2026-10-21, the deploy opcode is a toggle and a move order never stands a
deployed soldier up.

One instance, one game, hidden window.  ``--instance`` picks the directory, so
a busy test bench is never touched; the instance's spawn.ini is restored and
the game is stopped on the way out.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.native_commander_adapter import (NATIVE_ATTACK_MOVE,  # noqa: E402
                                          NATIVE_DEPLOY, NATIVE_MOVE,
                                          NATIVE_STOP, OBJECT_DEPLOYED,
                                          OBJECT_ON_MAP)
from env.ra2_env import RA2Env  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)


def object_row(fs, pointer: int) -> dict | None:
    """Look a live object up by its native self pointer."""
    snap = fs.read()
    if snap is None:
        return None
    objects = np.asarray(snap.get("objects"), dtype=np.uint32)
    if objects.size == 0:
        return None
    hits = np.nonzero(objects[:, 0] == np.uint32(pointer))[0]
    if not hits.size:
        return None
    row = objects[int(hits[0])]
    return {"slot": int(hits[0]), "type": int(row[1]),
            "house": int(row[2]), "x": int(row[3]), "y": int(row[4]),
            "health": int(row[5]), "flags": int(row[6]),
            "dest": (int(row[7]), int(row[8])),
            "mission": int(row[10]),
            "deployed": int(row[6]) & OBJECT_DEPLOYED,
            "on_map": int(row[6]) & OBJECT_ON_MAP,
            "frame": int(snap.get("frame", 0))}


def deploy_census(fs, kind_by_type: dict[int, int]) -> dict:
    """Count deployed/total live objects per abstract kind.

    The old probe trusted a single ``deployed`` bit that the bridge never
    filled in for infantry, so a negative result was unobservable by
    construction.  A census is the control: own infantry must read 0 deployed
    before the order and != 0 after it, and a bit stuck at 1 is as useless as
    a bit stuck at 0.
    """
    snap = fs.read()
    if snap is None:
        return {}
    objects = np.asarray(snap.get("objects"), dtype=np.uint32)
    if objects.size == 0:
        return {}
    live = (objects[:, 5] > 0) & ((objects[:, 6] & OBJECT_ON_MAP) != 0)
    out = {}
    for col, label in ((int(QueueKind.INFANTRY), "inf"),
                       (int(QueueKind.VEHICLE), "unit")):
        kinds = np.asarray([kind_by_type.get(int(t), -1) for t in objects[:, 1]],
                           dtype=np.int16)
        sel = live & (kinds == col)
        total = int(sel.sum())
        dep = int((sel & ((objects[:, 6] & OBJECT_DEPLOYED) != 0)).sum())
        out[label] = "%d/%d" % (dep, total)
    return out


def describe(base, type_names: dict[int, str]) -> str:
    slots = []
    for slot in base._deploy_slots:
        row = base._objects[slot]
        slots.append("%d:%s" % (slot, type_names.get(int(row[1]), "?")))
    return ("own=%d mobile=%d deployable=[%s]"
            % (len(base.own_slots), len(base.mobile_slots), ",".join(slots)))


def candidate_cells(base, origin, radii=(16, 10, 6, 3)):
    """Passable cells around ``origin``, farthest first.

    A one-cell hop is the easiest order to mistake for a no-op, and match #6's
    control MOVE failed outright, so the undeploy test needs a destination the
    same soldier is first shown to walk to -- tried from far to near.  Within a
    radius the friendly-ward cells come first: match #7 proved a reachable cell
    and then lost the subject to the AI on the walk there, which voided the
    whole undo ladder.
    """
    ox, oy = int(origin[0]), int(origin[1])
    home = base._base_cell or (ox, oy)
    for r in radii:
        ring = [(ox + dx, oy + dy) for dx, dy in
                ((r, 0), (-r, 0), (0, r), (0, -r),
                 (r, r), (r, -r), (-r, r), (-r, -r))]
        ring = [cell for cell in ring if base._cell_valid(cell)]
        ring.sort(key=lambda cell: abs(cell[0] - home[0])
                  + abs(cell[1] - home[1]))
        for cell in ring:
            yield cell


def cell_facts(base, cell):
    """Raw map-table values at ``cell`` -- what could explain a refused MOVE.

    ``_passable`` is only ``quick == 1``, and two matches showed cells that
    pass it yet never get walked to.  The layers are cheap to read, so each
    tried target is printed with them and one match is enough to pick the
    column that separates accepted from refused.
    """
    grid = base.map_grid or {}
    out = {}
    x, y = int(cell[0]), int(cell[1])
    for key in ("passability", "quick", "land_type", "level",
                "overlay_type"):
        arr = grid.get(key)
        if arr is None:
            continue
        a = np.asarray(arr)
        if y < a.shape[0] and x < a.shape[1]:
            out[key] = int(a[y, x])
    return out


def grid_histogram(base, top=6):
    """Value counts per map layer, so a single cell reading has context."""
    from collections import Counter
    grid = base.map_grid or {}
    out = {}
    for key in ("passability", "quick", "land_type", "overlay_type"):
        arr = grid.get(key)
        if arr is None:
            continue
        mask = base._passable if key == "quick" else None
        values = np.asarray(arr)
        if mask is not None and mask.shape == values.shape:
            values = values[mask]
        out[key] = Counter(values.reshape(-1).tolist()).most_common(top)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env1")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--wait-units", type=float, default=240.0,
                    help="seconds to produce/wait when the opening has no "
                         "deployable unit")
    ap.add_argument("--hold-steps", type=int, default=120,
                    help="env steps to run after issuing DEPLOY")
    ap.add_argument("--calib-attempts", type=int, default=6,
                    help="MOVE attempts spent finding a cell the undeployed "
                         "soldier demonstrably reaches")
    ap.add_argument("--reach-census", type=int, default=0,
                    help="sample this many _cell_valid targets and record "
                         "whether the engine walks to each, with map facts")
    ap.add_argument("--reach-only", action="store_true",
                    help="stop after the reach census (skips the deploy ladder)")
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
    verdict = "error"
    try:
        env = RA2Env(port=port, game_dir=str(inst), frame_skip=args.frame_skip,
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        print("DEPLOY_PROBE_START instance=%s port=%d hidden=1"
              % (args.instance, port), flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("DEPLOY_PROBE_OPENING ok=%d steps=%d info=%s"
              % (int(ok), steps, {k: str(v)[:40] for k, v in info.items()}),
              flush=True)
        if not ok:
            return 2

        # This probe must be able to point at a foot Deployer (GI), which the
        # shipped adapter deliberately masks off because opcode 1 cannot deploy
        # it -- so re-gate the head with the full rulesmd deploy list here.
        from env.ra2_rules import Capabilities
        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base = bundle["base"]
        items = bundle["items"]
        type_names = {int(it.pointer_self): it.name for it in items.values()}
        kind_by_type = {int(it.pointer_self): int(it.kind)
                        for it in items.values()}
        mask = base.observe()
        print("DEPLOY_PROBE OBS %s" % describe(base, type_names), flush=True)

        # Fallback: the scripted opening may produce only tanks.  Ask the
        # engine for a deployable infantry type and wait for it to arrive.
        if not base._deploy_slots:
            wanted = sorted((int(items[iid].cost), iid) for iid in items
                            if int(items[iid].pointer_self) in base._deploy_types
                            and int(items[iid].kind) != int(QueueKind.BUILDING))
            if not wanted:
                print("DEPLOY_PROBE_NO_CANDIDATE", flush=True)
                return 3
            t_wait = time.time() + args.wait_units
            last = None
            while time.time() < t_wait and not base._deploy_slots:
                last = base.translate(CommanderAction(
                    mode=CommandMode.PRODUCE, group=GroupMode.ALL,
                    item_id=wanted[0][1], queue=QueueKind.INFANTRY))
                env.step(int(Action.NOOP))
                base.observe()
            print("DEPLOY_PROBE_PRODUCE item=%s last=%s slots=%d"
                  % (type_names.get(int(items[wanted[0][1]].pointer_self),
                                    "?"), last, len(base._deploy_slots)),
                  flush=True)

        if not base._deploy_slots:
            print("DEPLOY_PROBE_RESULT none", flush=True)
            return 3

        mask = base.observe()
        mode_ok = int(mask["mode"][int(CommandMode.DEPLOY)])
        slot = int(base._deploy_slots[0])
        ptr = int(base._objects[slot][0])
        subject_type = int(base._objects[slot][1])

        def live_row():
            """The subject's row, or None once the pointer stopped being ours.

            Match #7: the GI under test died mid-ladder and the engine handed
            its native pointer to another object (slot 36 -> 121, type pointer
            changed, health 125 -> 400), so every row after that looked like a
            clean answer about a soldier that was no longer there.
            """
            cur = object_row(env.fs, ptr)
            if cur is None or cur["type"] != subject_type:
                return None
            return cur

        def rebind() -> bool:
            """Move the probe onto a still-living deployable unit.

            The attempt sequence takes minutes of match time, and the AI kills
            the first GI; a stale pointer makes every later order fail with the
            same engine error code as an unsupported command, which would read
            as a negative result.
            """
            nonlocal slot, ptr, subject_type
            base.observe()
            for cand in base._deploy_slots:
                row = base._objects[cand]
                live = object_row(env.fs, int(row[0]))
                if live and live["on_map"] and live["health"] > 0:
                    slot, ptr = int(cand), int(row[0])
                    subject_type = int(row[1])
                    print("DEPLOY_PROBE_REBIND slot=%d name=%s ptr=%#x %s"
                          % (slot, type_names.get(int(row[1]), "?"),
                             ptr, live), flush=True)
                    return True
            print("DEPLOY_PROBE_REBIND none deployable_slots=%d"
                  % len(base._deploy_slots), flush=True)
            return False

        # Acquire through the same liveness filter used for rebinding.  A dead
        # or still-in-limbo soldier accepts every order and does nothing, so an
        # unfiltered pick silently turns the whole run into a false negative
        # (measured 2026-10-21: DEPLOY_PROBE_TARGET health=0).
        if not rebind():
            print("DEPLOY_PROBE_RESULT no_live_target deployable=%d"
                  % len(base._deploy_slots), flush=True)
            return 4

        row = base._objects[slot]
        before = object_row(env.fs, ptr)
        name = type_names.get(int(row[1]), "?")
        print("DEPLOY_PROBE_TARGET slot=%d name=%s ptr=%#x mask_deploy=%d "
              "before=%s" % (slot, name, int(row[0]), mode_ok, before),
              flush=True)
        if before is None:
            return 4
        print("DEPLOY_PROBE_BASELINE_CENSUS %s"
              % deploy_census(env.fs, kind_by_type), flush=True)

        def step_until(steps, want_deployed):
            """Run the match until the deployed bit matches, or timeout."""
            cur, terminal = None, None
            for _ in range(steps):
                _, _, term, trunc, _ = env.step(int(Action.NOOP))
                cur = live_row()
                if cur is None:
                    continue
                if bool(cur["deployed"]) == want_deployed:
                    return cur, terminal
                if term or trunc:
                    return cur, (int(bool(term)), int(bool(trunc)))
            return cur, terminal

        def report(note, seq, cur):
            print("DEPLOY_ATTEMPT %s slotstate=%s ring=%s row=%s census=%s"
                  % (note, env.fs.command_state(seq),
                     env.fs.command_stats(), cur,
                     deploy_census(env.fs, kind_by_type)), flush=True)

        def step_n(steps):
            """Advance the match without waiting for a state change."""
            cur = None
            for _ in range(steps):
                _, _, term, trunc, _ = env.step(int(Action.NOOP))
                cur = live_row()
                if term or trunc:
                    break
            return cur

        def step_until_moved(steps, origin):
            """Run until the unit's cell differs from ``origin``, or timeout."""
            cur, term = None, None
            for _ in range(steps):
                _, _, term, trunc, _ = env.step(int(Action.NOOP))
                cur = live_row()
                if cur is None:
                    continue
                if (cur["x"] // 256, cur["y"] // 256) != origin:
                    return cur, term, True
                if term or trunc:
                    return cur, (int(bool(term)), int(bool(trunc))), False
            return cur, term, False

        def keep() -> bool:
            """Keep testing the *same* soldier the ladder already used.

            ``rebind`` walks the deployable list and picks the first live one,
            which silently switches the experiment to a never-deployed GI once
            combat kills or deploys the original -- and the round trip below is
            only evidence about deployment if it stays on one object.
            """
            base.observe()
            cur = live_row()
            if cur and cur["on_map"] and cur["health"] > 0:
                return True
            print("DEPLOY_PROBE_KEEP lost ptr=%#x row=%s" % (ptr, cur),
                  flush=True)
            return False

        outcomes = {}
        after = before
        terminal = None
        native_try_to_deploy = 4
        NATIVE_SELECT = 2

        # Reach census.  ``_passable`` is only ``quick == 1`` and matches #7/#8
        # showed the engine refusing some of the cells that pass it, so sample
        # targets that *all* passed the predicate and keep the map columns next
        # to each answer -- that is what turns "movement is unreliable" into a
        # predicate someone can tighten.
        if args.reach_census:
            from collections import Counter
            directions = (("W", -1, 0), ("E", 1, 0), ("N", 0, -1), ("S", 0, 1),
                          ("NW", -1, -1), ("NE", 1, -1),
                          ("SW", -1, 1), ("SE", 1, 1))
            radii = (6, 12, 18)
            seen = []
            rounds = 0
            while len(seen) < args.reach_census and \
                    rounds < 4 * args.reach_census:
                rounds += 1
                ox, oy = base._object_cell(slot)
                tag, dx, dy = directions[(rounds - 1) % len(directions)]
                r = radii[((rounds - 1) // len(directions)) % len(radii)]
                cell = (ox + dx * r, oy + dy * r)
                if not base._cell_valid(cell):
                    continue
                facts = cell_facts(base, cell)
                moved = base.translate(
                    CommanderAction(mode=CommandMode.MOVE, group=GroupMode.SLOT,
                                    unit_slot=slot, target_x=int(cell[0]),
                                    target_y=int(cell[1])),
                    generation=base.generation)
                cur, term, relocated = step_until_moved(args.hold_steps,
                                                        (ox, oy))
                terminal = term or terminal
                seen.append((cell, facts, bool(relocated)))
                print("MOVE_FACT dir=%s r=%d cell=%s facts=%s relocated=%d "
                      "move=%s row=%s"
                      % (tag, r, cell, facts, int(relocated), moved, cur),
                      flush=True)
                if not keep():
                    print("MOVE_CENSUS_STOP subject lost", flush=True)
                    break
            summary = {}
            for key in ("passability", "quick", "land_type", "level",
                        "overlay_type"):
                summary[key] = {
                    "moved": Counter(f.get(key, -1)
                                     for _, f, ok in seen if ok).most_common(4),
                    "refused": Counter(f.get(key, -1)
                                       for _, f, ok in seen
                                       if not ok).most_common(4),
                }
            print("MOVE_CENSUS n=%d moved=%d refused=%d summary=%s"
                  % (len(seen), sum(1 for _, _, ok in seen if ok),
                     sum(1 for _, _, ok in seen if not ok), summary), flush=True)
            if args.reach_only:
                return 0

        # Calibrate: find a cell this soldier demonstrably walks to *before* it
        # deploys.  Match #6 issued five MOVEs at a cell that the undeployed
        # soldier also refused to reach, so nothing there separated "deployed"
        # from "unreachable".  Kept out of ``outcomes`` because the attempt
        # ladder below tests deploy routes and a working MOVE must not
        # short-circuit it.
        origin = base._object_cell(slot)
        control_moved = None
        reach = None
        tried: set = set()
        for _ in range(args.calib_attempts):
            cell = next((c for c in candidate_cells(base, origin)
                         if c not in tried), None)
            if cell is None:
                break
            tried.add(cell)
            moved = base.translate(
                CommanderAction(mode=CommandMode.MOVE, group=GroupMode.SLOT,
                                unit_slot=slot, target_x=int(cell[0]),
                                target_y=int(cell[1])),
                generation=base.generation)
            cur, term, relocated = step_until_moved(args.hold_steps, origin)
            print("DEPLOY_CALIB origin=%s target=%s facts=%s move=%s "
                  "slotstate=%s row=%s relocated=%d"
                  % (origin, cell, cell_facts(base, cell), moved,
                     env.fs.command_state((moved.get("seqs") or [0])[0]),
                     cur, int(relocated)), flush=True)
            terminal = term or terminal
            if relocated:
                control_moved, reach = True, cell
                break
            origin = base._object_cell(slot)
        base.observe()
        print("DEPLOY_CALIB_GRID_HIST %s reach_facts=%s"
              % (grid_histogram(base),
                 cell_facts(base, reach) if reach else None), flush=True)
        if reach is None:
            print("DEPLOY_CALIB no_reachable_cell -- undo result is void",
                  flush=True)
        elif not keep():
            # The control belongs to the soldier that was walked; a rebound
            # target has no proven-reachable cell, so the undo test stays off.
            print("DEPLOY_CALIB target_lost_after_control reach=%s" % (reach,),
                  flush=True)
            control_moved, reach = None, None
            if not rebind():
                print("DEPLOY_PROBE_RESULT no_live_target deployable=%d"
                      % len(base._deploy_slots), flush=True)
                return 4

        # A1: exactly what the adapter emits today.
        res = base.translate(
            CommanderAction(mode=CommandMode.DEPLOY, group=GroupMode.SLOT,
                            unit_slot=slot), generation=base.generation)
        seq = (res.get("seqs") or [0])[0]
        after, terminal = step_until(args.hold_steps, True)
        report("adapter-deploy", seq, after)
        outcomes["adapter-deploy"] = bool(after and after["deployed"])

        # A2: select first, then deploy.  NETWORK_EVENT_Deploy is the Ctrl+D
        # hotkey; if the engine routes it through the selection set, an
        # unselected unit silently does nothing.
        if not outcomes["adapter-deploy"] and rebind():
            seq = env.fs.enqueue_unit_order(2, [ptr], has_coordinates=False)
            _, _ = step_until(20, True)
            objs = np.asarray((env.fs.read() or {}).get("objects", []),
                              dtype=np.uint32)
            n_sel = int(((objs[:, 6] & 8) != 0).sum()) if objs.size else 0
            print("DEPLOY_ATTEMPT select slotstate=%s selected_objects=%d"
                  % (env.fs.command_state(seq), n_sel), flush=True)
            res = base.translate(
                CommanderAction(mode=CommandMode.DEPLOY,
                                group=GroupMode.SLOT, unit_slot=slot),
                generation=base.generation)
            seq = (res.get("seqs") or [0])[0]
            after, terminal = step_until(args.hold_steps, True)
            report("select-then-deploy", seq, after)
            outcomes["select-then-deploy"] = bool(after and after["deployed"])

        # A3: give the unit a mission first.  unit_action() throws for
        # Mission_None/Mission_Construction before the switch runs.
        if not any(outcomes.values()) and rebind():
            cell = base._object_cell(slot)
            x, y, z = base._cell(*cell)
            env.fs.enqueue_unit_order(NATIVE_MOVE, [ptr], x=x, y=y, z=z,
                                      has_coordinates=True)
            _, _ = step_until(30, True)
            res = base.translate(
                CommanderAction(mode=CommandMode.DEPLOY,
                                group=GroupMode.SLOT, unit_slot=slot),
                generation=base.generation)
            seq = (res.get("seqs") or [0])[0]
            after, terminal = step_until(args.hold_steps, True)
            report("mission-then-deploy", seq, after)
            outcomes["mission-then-deploy"] = bool(after and after["deployed"])

        # A4: the dedicated opcode, for completeness — this build's switch has
        # no TRY_TO_DEPLOY case, so an error code here is the expected answer.
        if not any(outcomes.values()) and rebind():
            seq = env.fs.enqueue_unit_order(native_try_to_deploy, [ptr],
                                            has_coordinates=False)
            after_try, terminal = step_until(args.hold_steps, True)
            report("opcode-4", seq, after_try)
            outcomes["opcode-4"] = bool(
                after_try and after_try["deployed"])
            after = after_try or after

        # A5/A6: rulesmd line 308 says the engine already auto-deploys
        # Guard-mode GIs (AIAutoDeployFrameDelay=15,25,100 h,m,e), and
        # CMD_OP_UNIT_MISSION lets us name any native Mission, so the cheapest
        # possible deploy route is a stance -- no DLL change.  Mission_Guard=5,
        # Mission_Area_Guard=11 in the proto enum.
        guard_missions = (("area-guard", 11), ("guard", 5))
        for note, mission in guard_missions:
            if any(outcomes.values()) or not rebind():
                break
            cell = base._object_cell(slot)
            x, y, z = base._cell(*cell)
            seq = env.fs.enqueue_unit_mission(mission, [ptr], x=x, y=y, z=z,
                                              has_coordinates=True)
            after_guard, terminal = step_until(args.hold_steps, True)
            report("mission-%s" % note, seq, after_guard)
            outcomes["mission-%s" % note] = bool(
                after_guard and after_guard["deployed"])
            after = after_guard or after
            if outcomes["mission-%s" % note]:
                break
            # A7: stance first, then the click-style deploy on top of it.
            res = base.translate(
                CommanderAction(mode=CommandMode.DEPLOY,
                                group=GroupMode.SLOT, unit_slot=slot),
                generation=base.generation)
            seq = (res.get("seqs") or [0])[0]
            after_both, terminal = step_until(args.hold_steps, True)
            report("mission-%s-then-deploy" % note, seq, after_both)
            outcomes["mission-%s-then-deploy" % note] = bool(
                after_both and after_both["deployed"])
            after = after_both or after

        deployed = bool(after and after["deployed"])

        # Un-deploy check.  Since matches #5/#6 the adapter deliberately
        # refuses MOVE for a deployed object, so a translate-based attempt would
        # measure our own mask rather than the engine -- every route here goes
        # straight into the command ring.  The DEPLOY toggle runs last as a
        # positive control: without one route that is known to clear the bit,
        # "nothing cleared it" is unfalsifiable.
        cleared = None
        undo_routes = [("move-to-reach", NATIVE_MOVE, reach),
                       ("move-to-here", NATIVE_MOVE, None),
                       ("select-then-move", NATIVE_MOVE, reach, NATIVE_SELECT),
                       ("stop-then-move", NATIVE_MOVE, reach, NATIVE_STOP),
                       ("attack-move", NATIVE_ATTACK_MOVE, reach)]
        for route in undo_routes:
            tag, action, dest = route[0], route[1], route[2]
            prep = route[3] if len(route) > 3 else None
            if not deployed or reach is None or not keep():
                break
            cell = base._object_cell(slot) if dest is None else dest
            x, y, z = base._cell(*cell)
            if prep is not None:
                env.fs.enqueue_unit_order(prep, [ptr], has_coordinates=False)
                step_n(15)
            seq = env.fs.enqueue_unit_order(action, [ptr], x=x, y=y, z=z,
                                            has_coordinates=True)
            cur, _ = step_until(args.hold_steps, False)
            base.observe()
            valid = keep()
            hit = bool(valid and cur and not cur["deployed"])
            outcomes["undo-" + tag] = hit
            print("DEPLOY_UNDO tag=%s target=(%d,%d) seq=%s slotstate=%s "
                  "valid=%d row=%s mobile=%d deployable=%d census=%s cleared=%d"
                  % (tag, cell[0], cell[1], seq, env.fs.command_state(seq),
                     int(bool(valid)), cur, int(slot in base.mobile_slots),
                     int(slot in base._deploy_slots),
                     deploy_census(env.fs, kind_by_type), int(hit)), flush=True)
            if hit:
                cleared = cur
                break

        # Positive control, same soldier, only if it is still standing deployed.
        if deployed and not any(k.startswith("undo-") and v
                                for k, v in outcomes.items()) and keep():
            seq = env.fs.enqueue_unit_order(NATIVE_DEPLOY, [ptr],
                                            has_coordinates=False)
            cur, _ = step_until(args.hold_steps, False)
            valid = keep()
            hit = bool(valid and cur and not cur["deployed"])
            outcomes["toggle-undeploy"] = hit
            print("DEPLOY_UNDO tag=deploy-toggle seq=%s slotstate=%s valid=%d "
                  "row=%s cleared=%d"
                  % (seq, env.fs.command_state(seq), int(bool(valid)), cur,
                     int(hit)), flush=True)
            if hit:
                cleared = cur
        outcomes["move-undeploy"] = bool(
            cleared and not cleared["deployed"])
        outcomes["undo-ran-on-live-subject"] = bool(keep()) if deployed else False
        if deployed and not outcomes["undo-ran-on-live-subject"]:
            print("DEPLOY_UNDO_VOID subject died or pointer was recycled",
                  flush=True)
        outcomes["control-move"] = int(bool(control_moved))
        after = cleared or after

        # Two follow-ups now that the bit clears: is the soldier really back in
        # service afterwards (a MOVE must relocate it), and can the adapter
        # make a deployed one walk with the game's own right-click feel by
        # putting the toggle and the MOVE in the ring back to back?
        if outcomes["move-undeploy"] and keep() and reach is not None:
            origin = base._object_cell(slot)
            moved = base.translate(
                CommanderAction(mode=CommandMode.MOVE,
                                group=GroupMode.SLOT, unit_slot=slot,
                                target_x=int(reach[0]),
                                target_y=int(reach[1])),
                generation=base.generation)
            cur, _, relocated = step_until_moved(args.hold_steps, origin)
            print("DEPLOY_FREED target=%s move=%s relocated=%d row=%s"
                  % (reach, moved, int(relocated), cur), flush=True)
            outcomes["mobile-after-undeploy"] = bool(relocated)

        if not outcomes.get("mobile-after-undeploy") and keep() \
                and reach is not None:
            # Force the deployed state again, then try the compound order: the
            # toggle and the MOVE back to back in the ring, which is what an
            # adapter-side "right-click a deployed soldier" would have to emit.
            base.translate(CommanderAction(mode=CommandMode.DEPLOY,
                                           group=GroupMode.SLOT,
                                           unit_slot=slot),
                           generation=base.generation)
            stuck, _ = step_until(args.hold_steps, True)
            origin = base._object_cell(slot)
            if stuck and stuck["deployed"]:
                x, y, z = base._cell(*reach)
                env.fs.enqueue_unit_order(NATIVE_DEPLOY, [ptr],
                                          has_coordinates=False)
                seq = env.fs.enqueue_unit_order(NATIVE_MOVE, [ptr], x=x, y=y,
                                                z=z, has_coordinates=True)
                cur, _, relocated = step_until_moved(args.hold_steps, origin)
                print("DEPLOY_COMPOUND target=%s toggle+move=%s "
                      "relocated=%d row=%s"
                      % (reach, seq, int(relocated), cur), flush=True)
                outcomes["compound-stands-up"] = bool(relocated)
                after = object_row(env.fs, ptr) or after

        accepted = int(bool(res.get("ok")))
        verdict = "PASS" if deployed else "ACCEPTED_NOT_VISIBLE"
        print("DEPLOY_PROBE_VERDICT %s mask=%d accepted=%d outcomes=%s "
              "deployed_before=%d deployed_after=%d health=%d->%d "
              "cell=(%d,%d)->(%d,%d) terminal=%s"
              % (verdict, mode_ok, accepted,
                 {k: int(v) for k, v in outcomes.items()},
                 int(bool(before["deployed"])), int(deployed),
                 before["health"], after["health"] if after else -1,
                 before["x"] // 256, before["y"] // 256,
                 (after["x"] // 256) if after else -1,
                 (after["y"] // 256) if after else -1, terminal),
              flush=True)
        return 0 if deployed else 5
    except Exception:                                # noqa: BLE001
        traceback.print_exc()
        return 1
    finally:
        if env is not None and not args.no_cleanup:
            try:
                env.close()
            except Exception:
                pass
        if not args.no_cleanup:
            try:
                spawn.write_text(original, encoding="latin-1")
                print("DEPLOY_PROBE_SPAWN_RESTORED", flush=True)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
