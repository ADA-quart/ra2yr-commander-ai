"""DAgger collection for the v2 commander: learner actions, teacher labels."""
from __future__ import annotations

import argparse
import asyncio
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.faststate import CMD_STATE_EMPTY, CMD_STATE_RUNNING  # noqa: E402
from env.commander_contract_v2 import (CommanderActionV2, RepeatBin,  # noqa: E402
                                       label_with_target_cell,
                                       masked_valid_v2)
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig, OBS_VERSION)
from env.commander_policy_v2 import (build_policy,  # noqa: E402
                                     load_model_state)
from env.commander_teacher import (Scenario, ATTACK_MIN_VALUE,  # noqa: E402
                                   _army_cell, _army_committed,
                                   _attack_allowed, _attack_priority,
                                   _attack_target, _combat_slots,
                                   _enemy_distance_cells, _enemy_targets,
                                   _force_value, _is_defense_type,
                                   _is_miner_type,
                                   _aa_mobile_count,
                                   _pocket_rows, _pocket_values, _power_balance,
                                   _type_name,
                                   choose_scenario_action,
                                   choose_teacher_action)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.eval_commander_v2 import choose  # noqa: E402
from env.game_manager import kill_by_dir  # noqa: E402
from env.native_commander_adapter import (OBJECT_IN_LIMBO,  # noqa: E402
                                          OBJECT_IS_BUILDING,
                                          NativeCommanderAdapter,
                                          NativeCommanderAdapterV2)
from env.ra2_env import RA2Env  # noqa: E402

INST = AI / "instances" / "env127"
PORT = 14648
HEADS = ("mode", "group", "unit_slot", "target_slot", "target_cell",
         "item_id", "queue", "repeat")
REPEAT_MODES = (int(CommandMode.MOVE), int(CommandMode.ATTACK),
                int(CommandMode.DEFEND), int(CommandMode.HARVEST),
                int(CommandMode.SCOUT))


def teacher_to_v2(action: CommanderAction) -> CommanderActionV2:
    cell = -1
    if action.target_x >= 0 and action.target_y >= 0:
        x, y = int(action.target_x), int(action.target_y)
        if 0 <= x < 512 and 0 <= y < 512:
            cell = y * 512 + x
    repeat = (int(RepeatBin.FOUR) if int(action.mode) in REPEAT_MODES
              else int(RepeatBin.ONCE))
    return CommanderActionV2(
        mode=action.mode, group=action.group,
        unit_slot=action.unit_slot, target_slot=action.target_slot,
        target_cell=cell, item_id=action.item_id,
        queue=action.queue, repeat=repeat)


def outcome_column(n: int, verdict: str) -> np.ndarray:
    """One verdict per row; `-` means the episode never reached a terminal edge."""
    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")


def is_dead_label(teacher_ok: bool, executed_by_teacher: bool,
                  commands: int, mode: int) -> bool:
    """True when a teacher press taught the policy to press a dead button.

    NOOP is exempt: zero commands is what waiting *does*, and dropping those
    labels is how bc3 got 0 NOOP rows while NOOP was legal in all 4090 of them.
    """
    return (teacher_ok and executed_by_teacher and int(commands) == 0 and
            int(mode) != int(CommandMode.NOOP))


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="learner checkpoint; omit it with --exec teacher to "
                         "record teacher-only expert states")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--sample-every", type=int, default=8,
                    help="decisions between two records of a teacher decision "
                         "it keeps holding; a changed decision is always "
                         "recorded (1 records every step, as before)")
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=2)
    ap.add_argument("--handicap", type=int, default=2)
    ap.add_argument("--scenario", default="none",
                    choices=["none"] + [s.name.lower() for s in Scenario],
                    help="teacher scenario; 'none' uses the general teacher "
                         "and feeds scenario id 7 to the learner")
    ap.add_argument("--out", default=str(AI / "runs" / "dagger_v2.npz"))
    ap.add_argument("--instance", default="env127",
                    help="ai/instances/<name> to play on")
    ap.add_argument("--port", type=int, default=None,
                    help="websocket port; defaults to 14521 + the instance "
                         "index, the same derivation ppo_train_multi uses")
    ap.add_argument("--map", default=None,
                    help="overwrite this instance's spawnmap.ini with the named "
                         "pyra2yr map for the run, restored in the cleanup")
    ap.add_argument("--frame-skip", type=int, default=10,
                    help="frames to wait between decisions")
    ap.add_argument("--opening-timeout", type=float, default=600.0,
                    help="wall seconds allowed for the scripted opening")
    ap.add_argument("--exec", default="learner",
                    choices=["learner", "teacher", "mix"],
                    help="which policy drives the environment")
    ap.add_argument("--teacher-prob", type=float, default=0.5,
                    help="teacher share when --exec mix")
    args = ap.parse_args()

    inst = AI / "instances" / args.instance
    digits = "".join(c for c in args.instance if c.isdigit())
    if args.port:
        port = args.port
    elif digits:
        port = 14521 + int(digits)
    else:
        port = PORT
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    env = None
    M = None
    fs = None
    samples = []
    skipped = 0
    spawnmap_backup = None
    try:
        if args.map:
            import pyra2yr
            name = args.map if args.map.endswith(".map") else args.map + ".map"
            src = Path(pyra2yr.__file__).resolve().parent / "data" / name
            if not src.is_file():
                print("DAGGER_MAP_MISSING %s" % src, flush=True)
                return 2
            spawnmap = inst / "spawnmap.ini"
            spawnmap_backup = spawnmap.read_bytes()
            spawnmap.write_bytes(src.read_bytes())
            print("DAGGER_MAP name=%s src=%s" % (args.map, src), flush=True)
        model = None
        device = "cpu"
        if args.model:
            checkpoint = torch.load(args.model, map_location="cpu",
                                    weights_only=True)
            model = build_policy(
                checkpoint, global_dim=int(checkpoint["global_dim"]))
            report = load_model_state(model, checkpoint["model"])
            if report["resized"] or report["fresh"]:
                print("DAGGER_RESIZE resized=%s fresh=%s"
                      % (report["resized"], report["fresh"]), flush=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
        elif args.exec != "teacher":
            print("DAGGER_NO_MODEL --exec %s needs --model"
                  % args.exec, flush=True)
            return 2
        scenario_id = (7 if args.scenario == "none"
                       else int(Scenario[args.scenario.upper()]))
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty",
                           str(args.ai_difficulty))
        scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")
        print("DAGGER_STARTED units=%d ai=%d handicap=%d scenario=%s id=%d"
              % (args.units, args.ai_difficulty, args.handicap,
                 args.scenario, scenario_id), flush=True)
        # Reuse the env's scripted opening (deploy + base) instead of
        # hand-rolling one: the teacher's build branch picks the first building
        # item forever and the game silently rejects it, so a bare MCV deploy
        # yields zero buildings and a degenerate all-BUILD dataset.  The
        # opening also matches the state distribution eval/recording uses.
        env = RA2Env(port=port, game_dir=str(inst),
                     frame_skip=max(1, args.frame_skip),
                     poll_frequency=5, move_cooldown=4,
                     max_steps=10 ** 6)
        # A queued optional defense (pill box) can sit in limbo forever if no
        # legal spot is found; the opening waits on it and never finishes.
        # DAgger only needs the four economy/production buildings.
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        s0 = env.M.state.s
        print("DAGGER_MATCH frame=%d"
              % int(getattr(s0, "current_frame", 0) or 0), flush=True)
        t_open = time.time()
        while not env.opening_done and \
                time.time() - t_open < args.opening_timeout:
            _, _, term, trunc, info = env.step(0)
            if env.steps % 25 == 0:
                st_cur = env.M.state.s
                limbo = 0
                if st_cur is not None:
                    limbo = sum(1 for o in st_cur.objects
                                if getattr(o, "in_limbo", 0))
                print("DAGGER_OPENING_STEP step=%d frame=%s info=%s "
                      "limbo=%d place_attempts=%s"
                      % (env.steps,
                         int(getattr(st_cur, "current_frame", 0) or 0),
                         {k: str(v)[:70] for k, v in info.items()},
                         limbo,
                         dict(getattr(env.executor, "_place_attempts", {}))),
                      flush=True)
                if os.environ.get("RA2_OPEN_DEBUG") == "1" and st_cur:
                    from env import ra2_types as T
                    me = T.my_house(st_cur)
                    cy = T.my_conyard(st_cur, env.M.state)
                    pending = [(int(o.pointer_self), int(o.pointer_house),
                                env.executor._place_type_name(
                                    int(o.pointer_technotypeclass)),
                                int(getattr(o, "current_mission", -1)))
                               for o in st_cur.objects
                               if getattr(o, "in_limbo", 0)]
                    print("DAGGER_OPEN_DBG step=%d me=0x%x cy=%s pending=%s"
                          % (env.steps, int(me.self) if me else 0,
                             "yes" if cy is not None else "NO", pending),
                          flush=True)
            if getattr(env, "opening_dead", False):
                print("DAGGER_OPENING_LOST steps=%d wall=%.1fs"
                      % (env.steps, time.time() - t_open), flush=True)
                return 7
            if term or trunc:
                rows = []
                st = env.M.state.s
                if st is not None:
                    rows = ["%s cur=%d human=%d def=%d win=%d"
                            % (h.name, int(h.current_player),
                               int(h.is_human_player), int(h.defeated),
                               int(getattr(h, "is_winner", 0)))
                            for h in st.houses]
                print("DAGGER_OPENING_TERMINAL step=%d frame=%s outcome=%s "
                      "houses=%s"
                      % (env.steps, info.get("frame"),
                         info.get("outcome"), rows), flush=True)
                return 6
        if not env.opening_done:
            print("DAGGER_OPENING_TIMEOUT steps=%d wall=%.1fs"
                  % (env.steps, time.time() - t_open), flush=True)
            return 5
        print("DAGGER_OPENING done steps=%d wall=%.1fs"
              % (env.steps, time.time() - t_open), flush=True)
        M = env.M
        fs = env.fs
        if fs is None:
            print("DAGGER_NO_FASTSTATE", flush=True)
            return 3
        items, kinds = catalog_from_state(M.state)
        items_by_id = {int(it.item_id): it for it in items}
        names_by_typeptr = {int(it.pointer_self): it.name for it in items}
        type_ids = {item.pointer_self: item.item_id for item in items}
        sc = M.state.sc
        # `prerequisite_map` lives on the StateContainer and is only filled once
        # the manager has read the initial game state.  Without that guard the
        # whole negative-prerequisite path silently sees six empty groups and
        # masks the catalog instead of filtering it.
        pmap = sc.prerequisite_map if sc.has_initials() else None
        print("DAGGER_LEGAL catalog=%d with_prerequisites=%d groups=%s"
              % (len(items),
                 sum(1 for it in items if it.prerequisites),
                 "none" if pmap is None
                 else {k: len(v) for k, v in pmap.items()}), flush=True)
        # What the produce gate will actually press, cheapest first inside each
        # queue.  Every episode so far was diagnosed through item *ids*, and each
        # wrong guess cost a real match.
        cand = sorted((it for it in items
                       if it.cost and it.prerequisites),
                      key=lambda it: (it.kind, it.cost))
        print("DAGGER_CAND n=%d mobile=%s"
              % (len(cand),
                 ["%s/%s/%d" % (int(it.kind), it.name, it.cost)
                  for it in cand if int(it.kind) in (2, 3, 4)][:10]),
              flush=True)
        base = NativeCommanderAdapter(
            fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True,
            prerequisite_map=pmap)
        adapter = NativeCommanderAdapterV2(base)
        executor = env.executor
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        learner_actions = 0
        corrections = 0
        dead_labels = 0
        held = 0
        last_label = None
        reason_counts = Counter()
        last_learner = None
        last_frame = None
        # Decisions in a row during which the ring frame did not move.  An engine
        # that stopped ticking is not the match ending, and without this the
        # harness keeps playing a corpse: teacher_build2 env126 reported
        # money=2507 / bld=5 unchanged from step 850 to 900 with its game process
        # already gone, which would have written an episode of frozen state into
        # the expert data.  25 is reached in well under a minute because every
        # stalled decision already burns its 3 s frame-skip deadline.
        stall = 0
        term_seq = 0
        term_verdict = "-"
        # {object pointer: (press step, strength)} for wrench/depot targets, so
        # the HP rise is checkable after the press whether or not the slot
        # survives: slots are reused by the engine, pointers are not.
        repair_track: dict[int, tuple[int, int, int]] = {}
        # Repair command sequences whose ring slot has not been read since the
        # game thread drained it.  `result["ok"]` only means "enqueued and not
        # already settled as an error", so the code the fast bridge returned
        # (0 = pressed, 22/24/28/29/31 = refused by the wrench branch) has to be
        # read one decision later or the press count says nothing.
        pending_repair: list[tuple[int, int]] = []
        # The engine's own Mission for each tracked repair target, read through
        # the read-only field probe.  r41/r42 both left a sent vehicle 1.0-1.4
        # cells out with flat HP, and a distance alone cannot say whether the
        # order completed as a plain move (Guard=5) or the depot took it into
        # Repair (20).  `code` is the probe's own status (24 = object in limbo).
        pending_probe: list[tuple[int, int, int]] = []
        probe_mission: dict[int, tuple[int, int, int, int]] = {}
        t0 = time.time()
        out = Path(args.out)

        # A checkpoint, not only a final write: econfix5 lost the first episode
        # on env1 and env4 -- 1500 healthy steps, money at 18700 -- because
        # pyra2yr's teardown raised after the loop and the process died before
        # the save.  Re-writing every 200 decisions caps that loss.
        def _dump() -> None:
            actions = np.asarray([s["action"] for s in samples],
                                 dtype=np.int64)
            payload = {
                "obs_version": np.asarray([OBS_VERSION], dtype=np.int64),
                "contract_version": np.asarray([2], dtype=np.int64),
                "entities": np.asarray([s["entities"] for s in samples]),
                "entity_mask": np.asarray([s["entity_mask"] for s in samples]),
                "grid": np.asarray([s["grid"] for s in samples]),
                "global_": np.asarray([s["global"] for s in samples]),
                "action": actions,
                "reason": np.asarray([s["reason"] for s in samples]),
                "frame": np.asarray([s["frame"] for s in samples],
                                    dtype=np.int64),
                "scenario": np.asarray([s["scenario"] for s in samples],
                                       dtype=np.int64),
            }
            # The raw per-object flags word, so "was this enemy row discovered"
            # is checkable from the file itself (`runs/_fair_check_corpus.py`).
            # An encoder without the key must not stop a collection.
            flags_rows = []
            missing_flags = 0
            for s in samples:
                value = s.get("entity_flags")
                if value is None:
                    missing_flags += 1
                    value = np.zeros(len(s["entities"]), dtype=np.int32)
                flags_rows.append(np.asarray(value, dtype=np.int32))
            payload["entity_flags"] = np.asarray(flags_rows, dtype=np.int32)
            if missing_flags:
                print("DAGGER_FLAGS_MISSING %d" % missing_flags, flush=True)
            # The DLL already decided the verdict at the terminal edge, but no
            # column carried it into the file, so merge_commander filled every
            # row with "unknown" and rev-5's "clean corpus carries real
            # outcomes" gate could not be met by construction.
            payload["episode_outcome"] = outcome_column(
                len(samples), term_verdict)
            for i, name in enumerate(HEADS):
                payload["label_" + name] = actions[:, i]
                payload["mask_" + name] = np.asarray(
                    [s["mask"][name] for s in samples], dtype=np.int8)
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **payload)

        for step in range(args.steps):
            mask = adapter.observe()
            if mask is None:
                await asyncio.sleep(0.02)
                continue
            frame0 = int(base.snapshot.get("frame", 0) or 0)
            # The DLL owns the terminal edge: `terminal_seq` increments when the
            # match is decided and `terminal_kind == 2` is the victory case
            # (ra2_env._terminal_outcome).  Every long6k episode so far ended at
            # 1000-2050 decisions and was scored from the protobuf house list,
            # whose `defeated`/`is_winner` were 0 for all four houses -- that is
            # why four matches came out as neither win nor loss.
            seq_now = int(base.snapshot.get("terminal_seq", 0) or 0)
            if seq_now > term_seq:
                term_seq = seq_now
                kind = int(base.snapshot.get("terminal_kind", 0) or 0)
                term_verdict = "win" if kind == 2 else "loss"
                objs = base._objects
                standing = {}
                if objs.size:
                    buildings = objs[(objs[:, 6] & (1 << 9)) != 0]
                    if buildings.size:
                        for owner, count in zip(*np.unique(buildings[:, 2],
                                                           return_counts=True)):
                            standing[hex(int(owner))] = int(count)
                print("DAGGER_TERMINAL step=%d frame=%s kind=%d verdict=%s "
                      "own=0x%x own_bld=%d buildings_by_house=%s"
                      % (step, frame0, kind, term_verdict,
                         int(base._own_house), len(base.own_building_slots),
                         standing), flush=True)
            if last_frame is not None and frame0 + 1 < last_frame:
                # Read the houses *here*.  By the time the loop exits the engine
                # has reloaded the scenario, so the post-loop snapshot shows every
                # house alive and that is how three long6k matches were scored as
                # draws on 2026-10-21 while the restart itself went unexplained.
                st = M.state.s if M is not None else None
                rows = [] if st is None else [
                    "%s cur=%d def=%d win=%d"
                    % (h.name, int(h.current_player), int(h.defeated),
                       int(getattr(h, "is_winner", 0)))
                    for h in st.houses]
                print("DAGGER_RESTART step=%d frame=%d prev=%d verdict=%s "
                      "houses=%s"
                      % (step, frame0, last_frame, term_verdict, rows),
                      flush=True)
                break
            if last_frame is not None and frame0 == last_frame:
                stall += 1
            else:
                stall = 0
            if stall >= 25:
                st = M.state.s if M is not None else None
                rows = [] if st is None else [
                    "%s cur=%d def=%d win=%d"
                    % (h.name, int(h.current_player), int(h.defeated),
                       int(getattr(h, "is_winner", 0)))
                    for h in st.houses]
                print("DAGGER_DEAD_INSTANCE step=%d frame=%d stalled=%d "
                      "verdict=%s houses=%s"
                      % (step, frame0, stall, term_verdict, rows), flush=True)
                break
            last_frame = frame0
            obs = encoder.encode(base.snapshot, base.map_grid,
                                 type_kinds=base.type_kinds,
                                 own_house=base.own_house)
            # Without a checkpoint this is a pure expert-data farm.  The old
            # rounds mixed in a learner whose weights predate the passability
            # mask, so `--exec teacher` runs model-free and the learner head is
            # simply never consulted.
            learner = (choose(model, obs, mask, device, scenario_id,
                              item_kinds={it.item_id: int(it.kind)
                                          for it in items})
                       if model is not None else CommanderActionV2())
            if args.scenario == "none":
                teacher_decision = choose_teacher_action(base)
            else:
                teacher_decision = choose_scenario_action(
                    base, Scenario[args.scenario.upper()])
            correction = teacher_to_v2(teacher_decision.action)
            # Name the pressed button: a bare `produce-reinvest` count cannot
            # show that one item was pressed for 1500 decisions with no effect.
            pressed = items_by_id.get(int(teacher_decision.action.item_id))
            is_skip = teacher_decision.reason.startswith("scenario-skip:")
            if is_skip:
                skipped += 1
            learn_ok = model is not None and masked_valid_v2(mask, learner)
            teacher_ok = (not is_skip) and masked_valid_v2(mask, correction)
            if args.exec == "teacher" and teacher_ok:
                execute = correction
            elif args.exec == "mix" and teacher_ok and \
                    random.random() < args.teacher_prob:
                execute = correction
            else:
                execute = learner if learn_ok else correction
            if not masked_valid_v2(mask, execute):
                execute = CommanderActionV2()
            if learn_ok:
                learner_actions += 1
            if learn_ok and teacher_ok and \
                    correction.tuple() != learner.tuple():
                corrections += 1
            # A teacher that keeps pressing the same button produces one label
            # per decision and they are all identical: econfix1 stored 6643 of
            # them, 100% `produce-reinvest`, so a BC prior on that file only
            # learns "always press PRODUCE".  Record the edge where the decision
            # changes, then at most one label per `--sample-every` held steps.
            held = held + 1 if correction.tuple() == last_label else 0
            should_sample = teacher_ok and (
                correction.tuple() != last_label or
                held >= args.sample_every or
                learner.tuple() != last_learner)
            result = adapter.translate(execute,
                                       generation=base.generation)
            if int(execute.mode) == int(CommandMode.ATTACK) and step % 25 == 0:
                # 2026-10-23: siege probe issued 97-202 yard ATTACKs per game
                # (ok=True at every printed sample) and the army still sat 3-10
                # cells from its own base for 2800 decisions.  Probe2 proved the
                # channel can move and damage a structure, so log every 25th
                # attack with its slot cell and live hp: a sane cell + ok means
                # the engine took it and the stop is downstream; a bad cell or a
                # non-ok tells which layer refused.
                _tgt = int(execute.target_slot)
                _cell = (base._object_cell(_tgt)
                         if 0 <= _tgt < len(base._objects) else None)
                _hp = (int(base._objects[_tgt, 5])
                       if 0 <= _tgt < len(base._objects) else -1)
                _bld = (int((int(base._objects[_tgt, 6])
                             & OBJECT_IS_BUILDING) != 0)
                        if 0 <= _tgt < len(base._objects) else -1)
                _strike = getattr(base, "_teacher_strike", None)
                _strike_slot = -1
                if _strike:
                    _hit = np.nonzero(
                        np.asarray(base._objects)[:, 0] == int(_strike[1]))[0]
                    _strike_slot = int(_hit[0]) if _hit.size else -1
                # The target's type name is logged next to hp so "the raid
                # target was an aircraft" is read, not inferred from a strength
                # guess that a damaged ground unit can also match.
                _tn = (_type_name(base, int(base._objects[_tgt, 1]))
                       if 0 <= _tgt < len(base._objects) else None) or "?"
                print("DAGGER_ATK step=%d slot=%d cell=%s hp=%d bld=%d "
                      "tname=%s strike=%d ok=%s "
                      "cmds=%d why=%s reason=%s army=%d"
                      % (step, _tgt, _cell, _hp, _bld, _tn.replace(" ", "_"),
                         _strike_slot, result["ok"],
                         int(result.get("commands", 0)),
                         result.get("reason", ""),
                         teacher_decision.reason, len(_combat_slots(base))),
                      flush=True)
            if step % 25 == 0:
                _unr = getattr(base, "_teacher_unreachable", None) or {}
                if _unr:
                    print("DAGGER_UNREACH step=%d n=%d" % (step, len(_unr)),
                          flush=True)
            # A label the engine answered with zero commands teaches the policy
            # to press a dead button -- except NOOP, whose zero commands are the
            # intended effect.  Only teacher-executed rows are judged, so the
            # --exec mix keeps every state it visited.
            dead_label = is_dead_label(teacher_ok, execute is correction,
                                       result.get("commands", 0),
                                       correction.mode)
            if dead_label:
                dead_labels += 1
            if should_sample and not dead_label:
                held = 0
                last_label = correction.tuple()
                reason_counts[teacher_decision.reason] += 1
                reason = "dagger:" + teacher_decision.reason + (
                    ":" + pressed.name if pressed is not None else "")
                # Only the stored tuple is enriched with the target's map cell:
                # `execute`, `teacher_ok` and the hold-sampling identity above
                # all keep using `correction.tuple()`, so the engine sees the
                # same press and one teacher decision is still one label.  The
                # resolver is the v1 adapter's (`NativeCommanderAdapterV2` is a
                # thin facade with no `_object_cell` of its own).
                record = label_with_target_cell(
                    correction, mask, base._object_cell)
                samples.append({
                    **obs,
                    "action": record.tuple(),
                    "mask": {k: np.asarray(v, dtype=np.int8).copy()
                             for k, v in mask.items()},
                    "reason": reason,
                    "frame": int(base.snapshot.get("frame", 0)),
                    "scenario": scenario_id,
                })
                last_learner = learner.tuple()
            if pressed is not None and int(correction.mode) in (
                    int(CommandMode.PRODUCE), int(CommandMode.BUILD)) and \
                    teacher_ok and execute is correction:
                # The BUILD chain is the open question: env1/env2 of long6k_fix2
                # pressed a role building 6 times, the ring took every order
                # (commands=1), and the factory table showed no row for my house
                # at all -- while dry_heat showed one.  Either the table keys the
                # owner by something other than the house pointer I compare
                # against, or the order never reaches the yard queue.  Print both
                # raw tables at the press so the next episode settles it.
                fac_all = np.asarray(base.snapshot.get(
                    "factories", np.zeros((0, 8), dtype=np.uint32)),
                    dtype=np.uint32)
                objs_all = base._objects
                print("DAGGER_PRESS step=%d item=%s cost=%d ok=%s cmds=%d "
                      "why=%s money=%d own=0x%x house_ptrs=%s rows=%s "
                      "limbo=%d"
                      % (step, pressed.name, int(pressed.cost), result["ok"],
                         int(result.get("commands", 0)),
                         result.get("reason", ""), base._money,
                         int(base._own_house),
                         [hex(int(h[0])) for h in
                          np.asarray(base.snapshot.get("houses", np.zeros(
                              (0, 16), dtype=np.uint32)), dtype=np.uint32)],
                         [[hex(int(v)) for v in row]
                          for row in fac_all[:8]],
                         int(((objs_all[:, 2] == int(base._own_house)) &
                              ((objs_all[:, 6] & OBJECT_IN_LIMBO) != 0)).sum())
                         if objs_all.size else 0),
                      flush=True)
            if step % 12 == 0:
                try:
                    # `place_pending` reads `state.houses`, so it needs the
                    # protobuf State, not the pyra2yr StateManager.  Passing
                    # `M.state` raised AttributeError on every call since the
                    # native commander path existed, and the bare except hid it:
                    # that is why no episode ever placed a building (dagger_mob1:
                    # owned buildings 5 -> 1 across 1100 decisions, zero
                    # DAGGER_PLACED, while 8 build-role presses reported ok=True).
                    #
                    # It also has to run on the env's loop, not this one: `M` was
                    # built inside RA2Env._loop, and awaiting its coroutine from
                    # the harness loop is what turned every mid-episode placement
                    # into a Queue-bound-to-a-different-loop error or a hung task.
                    placed = await env.await_on_loop(
                        executor.place_pending(M.state.s), timeout=6)
                    if placed:
                        print("DAGGER_PLACED step=%d n=%d"
                              % (step, placed), flush=True)
                except Exception as exc:                   # noqa: BLE001
                    print("DAGGER_PLACE_ERR step=%d %s: %s"
                          % (step, type(exc).__name__, str(exc)[:100]),
                          flush=True)
            if step % 50 == 0:
                print("DAGGER_STEP step=%d frame=%s learner=%s teacher=%s "
                      "exec=%s ok=%s samples=%d corrections=%d skipped=%d "
                      "dead=%d reason=%s"
                      % (step, base.snapshot.get("frame"),
                         CommandMode(int(learner.mode)).name,
                         getattr(teacher_decision.action.mode, "name",
                                 teacher_decision.action.mode),
                         CommandMode(int(execute.mode)).name,
                         result["ok"], len(samples), corrections, skipped,
                         dead_labels, teacher_decision.reason),
                      flush=True)
                # Deploy needs both directions visible in one line: the squad
                # going down, coming back up, and the harvest cycle that pays
                # for it.  None of it is in the encoded observation.
                cargo = base.snapshot.get("cargo")
                miners = [slot for slot in base._own_slots
                          if _is_miner_type(base, int(base._objects[slot, 1]))]
                loads = ([] if cargo is None else
                         [round(float(np.asarray(cargo)[slot]), 1)
                          for slot in miners
                          if slot < np.asarray(cargo).size])
                print("DAGGER_STATE step=%d money=%d mobile=%d down=%d "
                      "ready=%d miners=%s loads=%s missions=%s refineries=%d"
                      % (step, base._money, len(base.mobile_slots),
                         len(base.deployed_slots),
                         len(base.deploy_ready_slots), miners, loads,
                         [int(base._objects[slot, 10]) for slot in miners],
                         len(base._refinery_slots)),
                      flush=True)
                # Production is the open question: 8 econfix2 episodes pressed
                # one item for 1500 decisions, money only ever rose and the army
                # decayed 15 -> 5, so one of these five numbers has to be wrong.
                fac = np.asarray(base.snapshot.get(
                    "factories", np.zeros((0, 8), dtype=np.uint32)),
                    dtype=np.uint32)
                own = int(base._own_house)
                mine = fac[fac[:, 0] == own] if fac.size else fac
                objs = base._objects
                # `queued` counts rows whose progress is running: the faststate
                # header calls factories cols 4..7 padding, but they are the
                # queue (`snap["factory_queue"]`, read by tensor_snapshot.py to
                # map the producing type), so the old `mine[:, 4:8] != 0` was a
                # real signal and progress is the one that separates "open" from
                # "finished, waiting to be placed".
                print("DAGGER_PROD step=%d press=%s legal=%d illegal=%d "
                      "fac=%d busy=%d queued=%d limbo=%d pwr=%d bld=%s"
                      % (step,
                         pressed.name if pressed is not None else "-",
                         int(mask["item_id"].sum()),
                         len(base.illegal_items), len(mine),
                         int((mine[:, 1] != 0).sum()) if mine.size else 0,
                         int(((mine[:, 2] != 0) & (mine[:, 2] < 1000)).sum())
                         if mine.size else 0,
                         int(((objs[:, 2] == own) &
                              ((objs[:, 6] & OBJECT_IN_LIMBO) != 0)).sum())
                         if objs.size else 0,
                         _power_balance(base),
                         sorted(names_by_typeptr.get(
                             int(objs[slot, 1]), "?")
                             for slot in base.own_building_slots)),
                      flush=True)
                # spend1 env1 ended `own_bld=0` with 110 mobile units still
                # standing, so the base is not lost for want of an army -- it is
                # lost with the army elsewhere.  Which side of that line a match
                # is on is these four numbers: how many enemies are visible, how
                # close the nearest one is to the base, how big the field force
                # is and how far *it* is from the base.
                try:
                    enemies = _enemy_targets(base)
                    d_enemy = [_enemy_distance_cells(base, s) for s in enemies]
                    ebld = [s for s in enemies
                            if int(base._objects[s, 6]) & OBJECT_IS_BUILDING]
                    yards = [s for s in ebld
                             if "construction yard" in
                             _type_name(base, int(base._objects[s, 1]))]
                    enemy_yard = len(yards)
                    # The yard's own HP, not the base total: r61 pressed the
                    # yard from 20 cells with 20 units and `enemy_bld_hp` never
                    # moved, which is only readable as "the press never landed"
                    # with the target's own number next to it.  -1 when no yard
                    # is visible, so the reader cannot mistake fog for damage.
                    yard_hp = (sum(int(base._objects[s, 5]) for s in yards)
                               if yards else -1)
                    bc = base._base_cell
                    army = _combat_slots(base)
                    d_army = ([((base._object_cell(s)[0] - bc[0]) ** 2
                                + (base._object_cell(s)[1] - bc[1]) ** 2) ** 0.5
                               for s in army] if bc else [])
                    # Two numbers for the dog rule: how many presses the
                    # adapter let through, and how many dogs actually stand.
                    # target9 had 181-247 presses and (by every indirect sign)
                    # zero deliveries, so both are needed to tell a working
                    # picket from a dead button.
                    dogs = sum(1 for slot in base._own_slots
                               if base._is_dog_type(
                                   int(base._objects[slot, 1])))
                    enemy_mobile = [s for s in enemies
                                    if not int(base._objects[s, 6])
                                    & OBJECT_IS_BUILDING]
                    atk_value = _force_value(base, army)
                    def_value = _force_value(base, enemy_mobile)
                    # The pocket the army would have to beat, and whether any
                    # visible target is beatable at all.  `atk_ok` is only the
                    # credit door; these two say what is behind it, because a
                    # 1.5x lead over the *units* on screen is how target22's
                    # 29-unit army got ordered into 24 Computer structures.
                    prows = _pocket_rows(base, enemies)
                    _pockets, pocket_min = _pocket_values(base, prows)
                    strike = _attack_target(base, enemies, atk_value)
                    # What the value floor is deciding: `props` counts visible
                    # objects the enemy book prices at less than ATTACK_MIN_VALUE
                    # (target23: pocket_min=0 from decision 300 on in all four
                    # arms, because a Cost=0 prop is always the cheapest pocket on
                    # the map), and `tfirst` is the top-priority candidate whether
                    # or not it was beatable.
                    props = sum(1 for r in prows
                                if r[3] < ATTACK_MIN_VALUE)
                    order = sorted(prows, key=lambda r: _attack_priority(
                        base, r[0], _army_cell(base)))
                    first = order[0][0] if order else None
                    # Round-26 measurements: `down` is the infantry standing in
                    # the deploy pose (the posture criterion), and `prism_d` the
                    # closest cell distance between two own Prism Cannons (-1
                    # with fewer than two) -- the chaining rule places them
                    # inside [PrismSupport] Range=8.
                    down = sum(1 for s in base.deployed_slots
                               if int(base._kind_for_type(
                                   int(base._objects[s, 1]))) ==
                               int(QueueKind.INFANTRY))
                    pcell = [base._object_cell(s)
                             for s in base.own_building_slots
                             if "prism" in (_type_name(
                                 base, int(base._objects[s, 1])) or "").lower()]
                    prism_d = (round(min(((a[0] - b[0]) ** 2
                                          + (a[1] - b[1]) ** 2) ** 0.5
                                         for i, a in enumerate(pcell)
                                         for b in pcell[i + 1:]), 1)
                               if len(pcell) >= 2 else -1)
                    # Prism *Tanks* in force -- the siege rule's own criterion.
                    # `own=` keeps the top four types, so a tank count that sits
                    # fifth was invisible: r61's env5 read as 0 there while the
                    # arm had bought seven of them.
                    prism = sum(
                        1 for s in base._own_slots
                        if int(base._objects[s, 6]) & 1
                        and not int(base._objects[s, 6]) & OBJECT_IN_LIMBO
                        and "prism tank" in (_type_name(
                            base, int(base._objects[s, 1])) or "").lower())

                    # Round-27 AA telemetry.  Static AA is countable from the
                    # `bld=` list; the mobile layer is not, and the doctrine
                    # under test is "one Patriot, the rest on IFVs/Guardian GIs"
                    # (26-C env2 asked for four Patriots at -50 power each).
                    aa_mob = _aa_mobile_count(base)

                    def _tag(slot):
                        if slot is None:
                            return "-"
                        name = _type_name(base, int(base._objects[slot, 1]))
                        row = next((r for r in prows if r[0] == int(slot)), None)
                        return "%s:%d:%d" % (
                            (name or "?").replace(" ", "_"),
                            int(row[3]) if row else -1,
                            int(_pockets.get(int(slot), -1)))

                    def _comp(base, slots, top=4):
                        counts = Counter(
                            (_type_name(base, int(base._objects[s, 1]))
                             or "?").replace(" ", "_") for s in slots)
                        return ",".join("%s:%d" % kv
                                        for kv in counts.most_common(top))

                    print("DAGGER_DEF step=%d bld=%d enemy=%d enemy_bld=%d "
                          "enemy_bld_hp=%d enemy_yard=%d enemy_near=%d "
                          "d_enemy_min=%s army=%d army_near=%d d_army_med=%s "
                          "dogs=%d dog_press=%d atk_val=%d def_val=%d "
                          "atk_ok=%d committed=%d pocket_min=%d strike=%d "
                          "props=%d down=%d aamob=%d prism_d=%s yard_hp=%d "
                          "prism=%d tgt=%s tfirst=%s own=%s foe=%s"
                          % (step, len(base.own_building_slots), len(enemies),
                             len(ebld),
                             sum(int(base._objects[s, 5]) for s in ebld),
                             enemy_yard,
                             sum(1 for d in d_enemy if d < 12.0),
                             round(min(d_enemy), 1) if d_enemy else -1,
                             len(army), sum(1 for d in d_army if d < 12.0),
                             round(sorted(d_army)[len(d_army) // 2], 1)
                             if d_army else -1,
                             dogs, int(base.dog_presses),
                             atk_value, def_value,
                             int(_attack_allowed(atk_value, def_value)),
                             int(_army_committed(base)),
                             pocket_min, int(strike is not None),
                             props, down, aa_mob, prism_d, yard_hp, prism,
                             _tag(strike), _tag(first),
                             _comp(base, army), _comp(base, enemy_mobile)),
                          flush=True)
                    # Three geometry claims that the outcome cannot arbitrate:
                    # the wrench actually raised a structure's HP, the idle
                    # army sits on separate home posts instead of one pile, and
                    # the defenses form a ring instead of a corner.  Every 50
                    # decisions is enough to see a trend without flooding the
                    # log the reader has to parse.
                    _home = [s for s, d in zip(army, d_army) if d <= 18.0]
                    _posts = [base._object_cell(s) for s in _home]
                    print("DAGGER_GUARD step=%d n=%d distinct=%d bld_rep=%d "
                          "veh_rep=%d woffs=%d cells=%s"
                          % (step, len(_home), len(set(_posts)),
                             len(base.repair_slots),
                             len(base.damaged_vehicle_slots),
                             base._wrench_off_n, _posts[:12]),
                          flush=True)
                    _defs = [base._object_cell(s)
                             for s in base.own_building_slots
                             if _is_defense_type(
                                 base, int(base._objects[s, 1]))]
                    print("DAGGER_DEFPOS step=%d n=%d cells=%s"
                          % (step, len(_defs), _defs), flush=True)
                    # Where the support structures sit relative to the yard.
                    # The placement order for them changed this round (band
                    # inside the defense ring instead of farthest-first), and
                    # nothing in the outcome can tell a depot that survived
                    # from one rebuilt in the same spot, so the radius is
                    # logged.  The depot anchor also fixes the dock cell
                    # (anchor + (1,1)) used by the repair order.
                    _sup = []
                    if bc is not None:
                        for _s in base.own_building_slots:
                            _nm = str(base._building_name.get(
                                base._building_slot.get(
                                    int(base._objects[_s, 1])), "")).lower()
                            if "depot" not in _nm and "battle lab" not in _nm \
                                    and "battlelab" not in _nm:
                                continue
                            _c = base._object_cell(_s)
                            _r = round(((_c[0] - bc[0]) ** 2 +
                                        (_c[1] - bc[1]) ** 2) ** 0.5, 1)
                            _sup.append((_nm, _c, _r))
                    print("DAGGER_SUPPORT step=%d yard=%s %s"
                          % (step, bc, _sup), flush=True)
                    _rows = []
                    # A docked vehicle heals; a vehicle still driving does not.
                    # Without the distance the flat HP of a vehicle sent to the
                    # depot cannot be told from a dock that refuses to repair.
                    _depot = base._depot_slot()
                    _dc = base._object_cell(int(_depot)) if _depot is not None \
                        else None
                    for _ptr, (_s0, _str0, _veh) in list(repair_track.items()):
                        _hit = np.nonzero(objs[:, 0] == _ptr)[0]
                        if not _hit.size:
                            repair_track.pop(_ptr, None)
                            continue
                        _slot = int(_hit[0])
                        _hp = int(objs[_slot, 5])
                        _d = -1.0
                        _cell = None
                        if _veh:
                            _cell = base._object_cell(_slot)
                        if _veh and _dc is not None:
                            _c = _cell
                            _d = round(((_c[0] - _dc[0]) ** 2 +
                                        (_c[1] - _dc[1]) ** 2) ** 0.5, 1)
                        _rows.append((hex(_ptr), _s0, _hp, _str0, _veh, _d,
                                      _cell))
                        _ps = base.fs.enqueue_field_probe(_ptr, 0, 3)
                        if _ps:
                            pending_probe.append((step, int(_ps), _ptr))
                        if _hp >= _str0:
                            repair_track.pop(_ptr, None)
                    if _rows:
                        # The credits column is what separates "the pad refuses
                        # to heal" from "the pad heals only while it is paid".
                        print("DAGGER_REPAIR_HP step=%d money=%d %s"
                              % (step, int(getattr(base, "_money", -1)),
                                 _rows), flush=True)
                        print("DAGGER_MISSION step=%d depot=%s %s"
                              % (step, _dc,
                                 [hex(p) + ":m%d:code%d@%d" % (v[3], v[2], v[0])
                                  for p, v in probe_mission.items()]),
                              flush=True)
                except Exception as exc:                   # noqa: BLE001
                    print("DAGGER_DEF_ERR step=%d %s: %s"
                          % (step, type(exc).__name__, str(exc)[:100]),
                          flush=True)
            if step == 0:
                acc, rejected, own_slots = base.legality_debug()
                print("DAGGER_PREQ accepted=%d own_building_slots=%d %s"
                      % (acc, len(own_slots), own_slots[:8]), flush=True)
                for line in rejected:
                    print("DAGGER_PREQ drop %s" % line, flush=True)
            if int(execute.mode) == int(CommandMode.DEPLOY):
                # One line per press.  The `down` count on the following
                # DAGGER_STATE is what separates "the order never landed"
                # (stays 0) from "each press undid the previous one"
                # (alternates); reading command_state here would only ever
                # show an empty ring, because no game tick has run yet.
                print("DAGGER_DEPLOY step=%d frame=%s n=%d down=%d ready=%d"
                      % (step, base.snapshot.get("frame"),
                         len(base.deploy_slots), len(base.deployed_slots),
                         len(base.deploy_ready_slots)), flush=True)
            if int(execute.mode) == int(CommandMode.REPAIR):
                # One line per press, with the target's pointer and HP, because
                # "the wrench was pressed" and "the wrench was accepted" are
                # different claims and neither says the HP moved.  Buildings go
                # through SetRepairState (group=ALL, cell target); a vehicle
                # goes to the depot (group=SLOT, Mission::Repair).  Nothing in
                # the observation carries a repair flag, so this log is the only
                # evidence for the criterion.
                # The teacher names the target differently per branch: a
                # structure is addressed by its cell (target_slot stays -1) and
                # a vehicle by unit_slot.  Reading target_slot for both was why
                # r35 logged 69 accepted presses with ptr=0x0 and therefore
                # tracked no HP at all.  ``execute`` is a V2 action (it has a
                # single ``target_cell`` head), so read the v1 view.
                _v = execute.to_v1()
                _tgt = int(_v.target_slot)
                if int(_v.group) == int(GroupMode.SLOT):
                    _tgt = int(_v.unit_slot)
                elif int(_v.target_x) >= 0:
                    _tgt = base._own_building_at(
                        (int(_v.target_x), int(_v.target_y)))
                    _tgt = -1 if _tgt is None else int(_tgt)
                _obj = (base._objects[_tgt] if 0 <= _tgt < len(base._objects)
                        else None)
                _ptr = int(_obj[0]) if _obj is not None else 0
                _hp = int(_obj[5]) if _obj is not None else -1
                _str = int(getattr(base, "_strength_by_type", {}).get(
                    int(_obj[1]), 0)) if _obj is not None else 0
                print("DAGGER_REPAIR step=%d frame=%s group=%s slot=%d "
                      "ptr=0x%x hp=%d str=%d money=%d ok=%s cmds=%d "
                      "why=%s reason=%s"
                      % (step, base.snapshot.get("frame"),
                         GroupMode(int(execute.group)).name, _tgt, _ptr,
                         _hp, _str, int(getattr(base, "_money", -1)),
                         result["ok"],
                         int(result.get("commands", 0)),
                         result.get("reason", ""), teacher_decision.reason),
                      flush=True)
                if _ptr and _str:
                    repair_track[_ptr] = (
                        step, _str,
                        int(int(execute.group) == int(GroupMode.SLOT)))
                _seqs = result.get("seqs") or []
                if _seqs:
                    pending_repair.append((step, int(_seqs[0])))

            if pending_repair:
                _still = []
                for _s, _seq in pending_repair:
                    _info = base.fs.command_state(_seq)
                    if int(_info.get("seq") or 0) != _seq:
                        continue
                    _state = int(_info.get("state") or 0)
                    if _state in (CMD_STATE_EMPTY, CMD_STATE_RUNNING):
                        _still.append((_s, _seq))
                        continue
                    print("DAGGER_REPAIR_CODE step=%d press_step=%d seq=%d "
                          "state=%d code=%d"
                          % (step, _s, _seq, _state, int(_info.get("code") or 0)),
                          flush=True)
                pending_repair = _still[:8]
            if pending_probe:
                _keep = []
                for _s, _seq, _ptr in pending_probe:
                    _info = base.fs.command_state(_seq)
                    if int(_info.get("seq") or 0) != _seq:
                        continue
                    _state = int(_info.get("state") or 0)
                    if _state in (CMD_STATE_EMPTY, CMD_STATE_RUNNING):
                        _keep.append((_s, _seq, _ptr))
                        continue
                    probe_mission[_ptr] = (step, _state,
                                           int(_info.get("code") or 0),
                                           int(_info.get("reserved0") or 0))
                pending_probe = _keep[:8]
            if step and step % 200 == 0:
                _dump()
            if args.frame_skip > 0:
                target = frame0 + args.frame_skip
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    snap = base.fs.read()
                    if snap is not None and \
                            int(snap.get("frame", 0) or 0) >= target:
                        break
                    await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.02)
        if not samples:
            print("DAGGER_EMPTY skipped=%d" % skipped, flush=True)
            return 4
        _dump()
        # Strength, not just hygiene: every round so far was scored on "did the
        # order land", and the goal is a commander that beats the AI and then
        # the user.  The protobuf houses carry `defeated` / `is_winner`, so one
        # line per episode turns collection into measurement.
        st = M.state.s if M is not None else None
        rows = [] if st is None else [
            "%s cur=%d def=%d win=%d" % (h.name, int(h.current_player),
                                         int(h.defeated),
                                         int(getattr(h, "is_winner", 0)))
            for h in st.houses]
        print("DAGGER_OUTCOME verdict=%s decisions=%d %s"
              % (term_verdict, step, rows), flush=True)
        print("DAGGER_REASONS " + " ".join(
            "%s=%d" % (reason, count)
            for reason, count in reason_counts.most_common()), flush=True)
        print("DAGGER_OK samples=%d learner_valid=%d corrections=%d "
              "skipped=%d path=%s wall=%.1fs"
              % (len(samples), learner_actions, corrections, skipped, out,
                 time.time() - t0), flush=True)
        return 0
    finally:
        try:
            if env is not None:
                env.close()
        except BaseException:
            pass
        try:
            if fs is not None:
                fs.close()
        except BaseException:
            pass
        spawn.write_text(original, encoding="latin-1")
        if spawnmap_backup is not None:
            (inst / "spawnmap.ini").write_bytes(spawnmap_backup)
        kill_by_dir(inst)
        print("DAGGER_CLEANUP spawn_restored=1 port=%d instance=%s "
              "spawnmap_restored=%d" % (port, args.instance,
                                        spawnmap_backup is not None),
              flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
