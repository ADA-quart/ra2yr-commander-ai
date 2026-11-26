"""Record commander decisions on top of the fixed Native opening/economy harness.

RA2Env owns launch, MCV deployment, power/refinery/barracks/factory opening,
unit production and placement.  The commander owns only high-level military
intent (and later economy intent).  This is the P2 skill-harness proof.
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
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig, OBS_VERSION)
from env.commander_contract_v2 import (CommanderActionV2, RepeatBin,  # noqa: E402
                                       ACTION_HEADS_V2, cell_from_xy)
from env.commander_teacher import (Scenario, choose_coverage_action,  # noqa: E402
                                   choose_scenario_action,
                                   choose_teacher_action)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.native_commander_adapter import (NativeCommanderAdapter,  # noqa: E402
                                          NativeCommanderAdapterV2)
from env.ra2_env import RA2Env  # noqa: E402

INST = AI / "instances" / "env127"
PORT = 14648
# A NOOP produced because the requested scenario/coverage state did not hold
# is not a supervision label.  Only state-conditioned actions are recorded.
SKIP_PREFIXES = ("scenario-skip:", "coverage-unavailable:",
                 "coverage-no-legal-target:")


def episode_labels(info: dict) -> tuple[str, float]:
    """Outcome/return shared by every sample of the recorded episode."""
    outcome = str(info.get("outcome") or "running")
    return outcome, float(info.get("episode_reward", 0.0) or 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--sample-every", type=int, default=1)
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=2)
    ap.add_argument("--handicap", type=int, default=2)
    ap.add_argument("--coverage", action="store_true",
                    help="cycle all legal commander modes instead of the v0 teacher")
    ap.add_argument("--scenario", default=None,
                    choices=[s.name.lower() for s in Scenario],
                    help="state-conditioned scenario label source")
    ap.add_argument("--contract-v2", action="store_true",
                    help="record joint target-cell/repeat labels and masks")
    ap.add_argument("--out", default=str(AI / "runs" /
                                         "commander_harness_v0.npz"))
    args = ap.parse_args()
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    env = None
    samples = []
    scenario_id = (int(Scenario[args.scenario.upper()])
                   if args.scenario else 7)
    try:
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty",
                           str(args.ai_difficulty))
        scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")
        env = RA2Env(
            port=PORT, game_dir=str(INST), frame_skip=10,
            poll_frequency=30, max_steps=args.steps, auto_launch=True)
        # The commander only needs a valid military/economy base to start.
        # Do not make the fixed harness spend the whole recording on optional
        # late-game defenses; those remain commander/curriculum decisions.
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        if env.M is None or env.fs is None:
            print("HARNESS_NO_FASTSTATE", flush=True)
            return 2
        items, kinds = catalog_from_state(env.M.state)
        type_ids = {item.pointer_self: item.item_id for item in items}
        adapter = NativeCommanderAdapter(
            env.fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True)
        adapter_v2 = NativeCommanderAdapterV2(adapter) if args.contract_v2 \
            else None
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        last = None
        last_info = {}
        skipped = 0
        t0 = time.time()
        for step in range(args.steps):
            # Fixed harness does the opening/economy/placement work.  NOOP
            # keeps the legacy action from competing with the commander.
            _obs, _reward, term, trunc, info = env.step(int(Action.NOOP))
            last_info = info
            mask = adapter_v2.observe() if adapter_v2 is not None \
                else adapter.observe()
            if mask is None:
                if term or trunc:
                    print("HARNESS_MATCH_END_NO_MASK", step, flush=True)
                    break
                continue
            # Do not let commander unit commands race the construction-yard
            # placement queue.  The fixed opening owns the first phase; the
            # learned commander starts only after the base is valid.
            if not env.opening_done:
                if step % 50 == 0:
                    print("HARNESS_OPENING step=%d frame=%s info=%s"
                          % (step, adapter.snapshot.get("frame"),
                             str(info.get("opening",
                                          info.get("msg", "")))[:80]),
                          flush=True)
                if term or trunc:
                    break
                continue
            if args.scenario:
                scenario = Scenario[args.scenario.upper()]
                decision = choose_scenario_action(adapter, scenario)
            elif args.coverage:
                modes = (1, 2, 3, 4, 5, 6, 7, 8)
                decision = choose_coverage_action(
                    adapter, modes[step % len(modes)])
                if int(decision.action.mode) == 0:
                    for offset in range(1, len(modes)):
                        candidate = choose_coverage_action(
                            adapter, modes[(step + offset) % len(modes)])
                        if int(candidate.action.mode) != 0:
                            decision = candidate
                            break
            else:
                decision = choose_teacher_action(adapter)
            action = decision.action
            if adapter_v2 is not None:
                cell = (cell_from_xy(action.target_x, action.target_y)
                        if action.target_x >= 0 and action.target_y >= 0
                        else -1)
                repeat = (int(RepeatBin.FOUR) if int(action.mode) in
                          (1, 2, 3, 4, 8) else int(RepeatBin.ONCE))
                action_v2 = CommanderActionV2(
                    mode=action.mode, group=action.group,
                    unit_slot=action.unit_slot,
                    target_slot=action.target_slot,
                    target_cell=cell, item_id=action.item_id,
                    queue=action.queue, repeat=repeat)
                result = adapter_v2.translate(
                    action_v2, generation=adapter.generation)
                record_action = action_v2
            else:
                result = adapter.translate(
                    action, generation=adapter.generation)
                record_action = action
            if not result["ok"]:
                print("HARNESS_REJECT step=%d %s"
                      % (step, result["reason"]), flush=True)
                continue
            is_skip = decision.reason.startswith(SKIP_PREFIXES)
            if is_skip:
                skipped += 1
            if not is_skip and (step % args.sample_every == 0 or
                                record_action.tuple() != last):
                obs = encoder.encode(
                    adapter.snapshot, adapter.map_grid,
                    type_kinds=adapter.type_kinds,
                    own_house=adapter.own_house)
                samples.append({
                    **obs,
                    "action": record_action.tuple(),
                    "mask": {k: np.asarray(v, dtype=np.int8).copy()
                             for k, v in mask.items()},
                    "reason": decision.reason,
                    "frame": int(adapter.snapshot.get("frame", 0)),
                    "scenario": scenario_id,
                })
                last = record_action.tuple()
            if step % 50 == 0:
                print("HARNESS step=%d frame=%s opening=%s action=%s "
                      "samples=%d skipped=%d info=%s"
                      % (step, adapter.snapshot.get("frame"),
                         env.opening_done,
                         getattr(record_action.mode, "name", record_action.mode),
                         len(samples), skipped,
                         str(info.get("opening", info.get("msg", "")))[:60]),
                      flush=True)
            if term or trunc:
                print("HARNESS_MATCH_END", step, flush=True)
                break
        if not samples:
            print("HARNESS_EMPTY", flush=True)
            return 3
        outcome, episode_return = episode_labels(last_info)
        actions = np.asarray([s["action"] for s in samples], dtype=np.int64)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "obs_version": np.asarray([OBS_VERSION], dtype=np.int64),
            "contract_version": np.asarray(
                [2 if args.contract_v2 else 1], dtype=np.int64),
            "entities": np.asarray([s["entities"] for s in samples]),
            "entity_mask": np.asarray([s["entity_mask"] for s in samples]),
            "entity_flags": np.asarray([s["entity_flags"] for s in samples],
                                       dtype=np.int32),
            "grid": np.asarray([s["grid"] for s in samples]),
            "global_": np.asarray([s["global"] for s in samples]),
            "action": actions,
            "reason": np.asarray([s["reason"] for s in samples]),
            "frame": np.asarray([s["frame"] for s in samples],
                                dtype=np.int64),
            "scenario": np.asarray([s["scenario"] for s in samples],
                                   dtype=np.int64),
            "episode_outcome": np.full(len(samples), outcome),
            "episode_return": np.full(len(samples), episode_return,
                                      dtype=np.float32),
        }
        head_names = ("mode", "group", "unit_slot", "target_slot",
                      "target_cell", "item_id", "queue", "repeat") \
            if args.contract_v2 else ("mode", "group", "unit_slot",
                                      "target_slot", "target_x", "target_y",
                                      "item_id", "queue")
        for i, name in enumerate(head_names):
            payload["label_" + name] = actions[:, i]
            payload["mask_" + name] = np.asarray(
                [s["mask"][name] for s in samples], dtype=np.int8)
        np.savez_compressed(out, **payload)
        print("HARNESS_DATASET_OK samples=%d skipped=%d outcome=%s "
              "return=%.2f path=%s wall=%.1fs"
              % (len(samples), skipped, outcome, episode_return, out,
                 time.time() - t0), flush=True)
        return 0
    finally:
        if env is not None:
            env.close()
        spawn.write_text(original, encoding="latin-1")
        print("HARNESS_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
