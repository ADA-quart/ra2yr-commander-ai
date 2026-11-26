"""Evaluate a v2 commander only after the fixed opening harness is ready."""
from __future__ import annotations

import argparse
import json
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
import torch  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_contract import CommandMode  # noqa: E402
from env.commander_contract_v2 import (CommanderActionV2, RepeatBin,  # noqa: E402
                                       masked_valid_v2)
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_policy_v2 import (build_policy,  # noqa: E402
                                     load_model_state)
from env.commander_teacher import (Scenario,  # noqa: E402
                                   _is_miner_type, choose_teacher_action)
from env.dagger_commander import teacher_to_v2  # noqa: E402
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.eval_commander_v2 import choose  # noqa: E402
from env.native_commander_adapter import (NativeCommanderAdapter,  # noqa: E402
                                          NativeCommanderAdapterV2)
from env.ra2_env import RA2Env  # noqa: E402
from env.train_commander_ppo_v2 import sample_action  # noqa: E402

INST = AI / "instances" / "env127"
PORT = 14648


def _own_power(base) -> tuple[float, float]:
    """Own house's (power_out, power_drain) from the houses row.

    A harvester that docks but sells nothing is exactly what a blacked-out
    refinery looks like, and the frozen cargo registers on mission 12 looked
    like it -- so read the power word instead of guessing.
    """
    houses = base.snapshot.get("houses")
    if houses is None:
        return 0.0, 0.0
    for row in houses:
        if int(row[0]) == int(base.own_house):
            return float(row[2]), float(row[3])
    return 0.0, 0.0


def _miner_state(base) -> tuple[int, list[int], list[float]]:
    """How many harvesters are alive, their mission words, and their holds.

    The mode histogram could not show why the teacher starved at money 300: it
    records which order was issued, not whether a miner was ever left sitting
    on mission 10/12 while the army attacked.
    """
    if base._objects is None:
        return 0, [], []
    slots = [int(s) for s in base.mobile_slots
             if _is_miner_type(base, int(base._objects[s, 1]))]
    missions = [int(base._objects[s, 10]) for s in slots]
    cargo = base.snapshot.get("cargo")
    loads = ([] if cargo is None else
             [round(float(np.asarray(cargo)[s]), 1) for s in slots
              if s < np.asarray(cargo).size])
    return len(slots), missions, loads


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--policy", default="ckpt", choices=["ckpt", "teacher"],
                    help="'teacher' drives the game with the hand-written "
                         "rule teacher, i.e. measures the teacher itself "
                         "instead of a policy imitating it")
    ap.add_argument("--map", default=None,
                    help="pyra2yr map name (arctic_circle / dry_heat) to "
                         "overwrite the instance spawnmap.ini with; restored "
                         "on exit")
    ap.add_argument("--steps", type=int, default=100,
                    help="decision steps after the fixed opening")
    ap.add_argument("--opening-timeout", type=int, default=800,
                    help="max env steps allowed for the fixed opening")
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=2)
    ap.add_argument("--handicap", type=int, default=2)
    ap.add_argument("--scenario", default="none",
                    choices=["none"] + [s.name.lower() for s in Scenario],
                    help="'none' feeds the unknown scenario id (7), which is "
                         "the deployment condition")
    ap.add_argument("--sample", action="store_true",
                    help="use the PPO trainer's sampler (identical to "
                         "training rollouts) instead of argmax")
    ap.add_argument("--report", default=str(AI / "runs" /
                                            "eval_v2_harness.json"))
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--legacy-mask", action="store_true",
                    help="restore the pre-calibration walkability rule "
                         "(quick == 1) for this run only, as the control arm "
                         "of the passability-mask change")
    args = ap.parse_args()
    if args.legacy_mask:
        from env import commander_observation, native_commander_adapter

        def legacy_mask(grid):
            return np.asarray(grid.get("quick"), dtype=np.uint8) == 1

        commander_observation.passable_mask = legacy_mask
        native_commander_adapter.passable_mask = legacy_mask
    np.random.seed(args.seed)
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    env = None
    spawnmap_backup = None
    try:
        scenario_text = set_units(original, args.units)
        scenario_text = set_key(scenario_text, "AIPlayers",
                                str(args.ai_players))
        scenario_text = set_key(scenario_text, "AIDifficulty",
                                str(args.ai_difficulty))
        scenario_text = set_handicap(scenario_text, args.handicap)
        spawn.write_text(scenario_text, encoding="latin-1")
        if args.map:
            import pyra2yr
            name = args.map if args.map.endswith(".map") else args.map + ".map"
            src = Path(pyra2yr.__file__).resolve().parent / "data" / name
            if not src.is_file():
                print("V2_HARNESS_MAP_MISSING %s" % src, flush=True)
                return 2
            spawnmap = INST / "spawnmap.ini"
            spawnmap_backup = spawnmap.read_bytes()
            spawnmap.write_bytes(src.read_bytes())
            print("V2_HARNESS_MAP name=%s src=%s" % (args.map, src), flush=True)
        model = ckpt = None
        if args.policy == "ckpt":
            if not args.model:
                print("V2_HARNESS_NO_MODEL --policy ckpt needs --model",
                      flush=True)
                return 2
            ckpt = torch.load(args.model, map_location="cpu",
                              weights_only=True)
            model = build_policy(ckpt, global_dim=int(ckpt["global_dim"]))
            report = load_model_state(model, ckpt["model"])
            if report["resized"] or report["fresh"]:
                print("V2_HARNESS_RESIZE resized=%s fresh=%s"
                      % (report["resized"], report["fresh"]), flush=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device).eval()
        scenario_id = (7 if args.scenario == "none"
                       else int(Scenario[args.scenario.upper()]))
        print("V2_HARNESS_SCENARIO policy=%s name=%s id=%d ckpt_mode=%s"
              % (args.policy, args.scenario, scenario_id,
                 (ckpt or {}).get("scenario_mode", "unknown")), flush=True)
        env = RA2Env(
            port=PORT, game_dir=str(INST), frame_skip=10,
            poll_frequency=30, max_steps=args.opening_timeout,
            auto_launch=True)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        items, kinds = catalog_from_state(env.M.state)
        type_ids = {it.pointer_self: it.item_id for it in items}
        # Mask parity with the collector (dagger_commander.py:242): without the
        # PrerequisiteGroups table every negative prerequisite tests True, so
        # BUILD/PRODUCE stay legal on items the engine will silently refuse.
        _sc = env.M.state.sc
        pmap = _sc.prerequisite_map if _sc.has_initials() else None
        print("V2_HARNESS_LEGAL catalog=%d groups=%s"
              % (len(items), "none" if pmap is None
                 else {k: len(v) for k, v in pmap.items()}), flush=True)
        base = NativeCommanderAdapter(
            env.fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True,
            prerequisite_map=pmap)
        adapter = NativeCommanderAdapterV2(base)
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        waiting = 0
        accepted = rejected = commands = invalid = 0
        modes = {}
        repeats = {}
        # Mask-vs-prior attribution.  A checkpoint that never presses PRODUCE
        # is only a collapsed prior if PRODUCE was legal while it abstained, so
        # legality is counted independently of what was actually chosen.
        mode_legal = {}
        legal_item_steps = 0
        legal_item_total = 0
        modes_when_produce_legal = {}
        last_info = {}
        decisions = 0
        frames = 0
        t0 = time.time()
        while waiting < args.opening_timeout and not env.opening_done:
            _o, _r, term, trunc, info = env.step(int(Action.NOOP))
            last_info = info
            waiting += 1
            if term or trunc:
                break
        if not env.opening_done:
            print("V2_HARNESS_EVAL_OPENING_TIMEOUT waiting=%d outcome=%s"
                  % (waiting, last_info.get("outcome")), flush=True)
            return 2
        # Give the decision phase its own step budget after the opening.
        env.max_steps = env.steps + args.steps
        items_by_id = {int(it.item_id): it for it in items}
        term = trunc = False
        info = last_info
        for step in range(args.steps):
            # Same order as PPO rollouts: observe, act, then advance one step.
            mask = adapter.observe()
            if mask is None:
                _o, _r, term, trunc, info = env.step(int(Action.NOOP))
                last_info = info
                frames = int(info.get("frame", frames) or frames)
                if term or trunc:
                    break
                continue
            obs = encoder.encode(base.snapshot, base.map_grid,
                                 type_kinds=base.type_kinds,
                                 own_house=base.own_house)
            if args.policy == "teacher":
                action = teacher_to_v2(choose_teacher_action(base).action)
                if not masked_valid_v2(mask, action):
                    invalid += 1
                    action = CommanderActionV2()
            elif args.sample:
                # Use the trainer's own sampler so evaluation and rollouts
                # share one action distribution (masks, repeat bins, ATTACK
                # target restriction, coarse-cell resolution).
                picked = sample_action(model, obs, mask, base, items_by_id,
                                       device, scenario_id)
                action = (CommanderActionV2.from_tuple(picked["action"])
                          if picked is not None else CommanderActionV2())
            else:
                action = choose(model, obs, mask, device, scenario_id,
                                item_kinds={it.item_id: int(it.kind)
                                            for it in items})
                if not masked_valid_v2(mask, action):
                    action = CommanderActionV2()
            mask_arr = np.asarray(mask["mode"])
            produce_legal = bool(int(mask_arr[int(CommandMode.PRODUCE)]))
            for _m in CommandMode:
                if int(mask_arr[int(_m)]):
                    mode_legal[_m.name] = mode_legal.get(_m.name, 0) + 1
            n_legal_items = int(np.asarray(mask["item_id"]).sum())
            legal_item_total += n_legal_items
            if n_legal_items:
                legal_item_steps += 1
            if produce_legal:
                _cname = CommandMode(int(action.mode)).name
                modes_when_produce_legal[_cname] = (
                    modes_when_produce_legal.get(_cname, 0) + 1)
            result = adapter.translate(action, generation=base.generation)
            if result["ok"]:
                accepted += 1
                commands += int(result["commands"])
                name = CommandMode(int(action.mode)).name
                modes[name] = modes.get(name, 0) + 1
                rep = RepeatBin(int(action.repeat)).name
                repeats[rep] = repeats.get(rep, 0) + 1
            else:
                rejected += 1
            decisions += 1
            if step % 50 == 0:
                n_miners, missions, loads = _miner_state(base)
                out, drain = _own_power(base)
                print("V2_HARNESS step=%d frame=%s action=%s ok=%d reject=%d "
                      "money=%d power=%.0f/%.0f miners=%d missions=%s loads=%s"
                      % (step, base.snapshot.get("frame"),
                         CommandMode(int(action.mode)).name,
                         accepted, rejected, base._money, out, drain,
                         n_miners, missions, loads), flush=True)
            _o, _r, term, trunc, info = env.step(int(Action.NOOP))
            last_info = info
            frames = int(info.get("frame", frames) or frames)
            if term or trunc:
                print("V2_HARNESS_MATCH_END step=%d outcome=%s frame=%s"
                      % (step, info.get("outcome"), info.get("frame")),
                      flush=True)
                break
        # Prefer the snapshot the terminal step actually consumed: a fresh
        # fs.read() can already belong to an auto-restarted match.
        raw = getattr(env, "_last_snap", None)
        if raw is None and env.fs is not None:
            raw = env.fs.read()
        if raw is None:
            raw = base.snapshot
        my_hp, enemy_hp, money, my_buildings = env._side_value_fast(raw)
        n_miners, miner_missions, miner_loads = _miner_state(base)
        flags = np.asarray(raw["objects"][:, 6])
        on_map = (flags & 1).astype(bool)
        is_bld = (flags & (1 << 9)).astype(bool)
        house = np.asarray(raw["objects"][:, 2])
        own = int(base.own_house)
        # A killed unit stays on the map as a wreck with health 0, and the old
        # count included it: the tactical-gate matches ended with `my_hp=0`
        # beside `my_units=115`, which is only consistent if every one of those
        # 115 was a corpse.  Counting wrecks as an army made the "survival"
        # numbers meaningless in exactly the way the pre-mask baselines were.
        hp = np.asarray(raw["objects"][:, 5], dtype=np.int32)
        alive = hp > 0
        my_units = int(((house == own) & on_map & ~is_bld & alive).sum())
        real = set()
        for i, row in enumerate(raw["houses"]):
            if i < len(raw["factions"]) and \
                    raw["factions"][i] in ("Neutral", "Special"):
                continue
            if int(row[4]) & 1:
                continue
            real.add(int(row[0]))
        enemy_mask = (np.isin(house, list(real)) &
                      (house != own) & (house != 0) & on_map)
        enemy_units = int((enemy_mask & ~is_bld & alive).sum())
        enemy_structures = int((enemy_mask & is_bld & alive).sum())
        known = base._known_cells
        if known is None and base.map_grid is not None:
            known = base.map_grid.get("known")
        known = np.asarray(known, dtype=bool) if known is not None else None
        explored_cells = int(np.count_nonzero(known)) if known is not None \
            else 0
        total_cells = int(known.size) if known is not None else 0
        explored_ratio = (explored_cells / total_cells) if total_cells else 0.0
        outcome = last_info.get("outcome") or "running"
        episode_reward = float(last_info.get("episode_reward", 0.0))
        report = {
            "model": str(args.model),
            "policy": args.policy,
            "legacy_mask": bool(args.legacy_mask),
            "map": args.map or "instance-default",
            "teacher_invalid": invalid,
            "scenario": args.scenario,
            "scenario_id": scenario_id,
            "checkpoint_scenario_mode": (ckpt or {}).get("scenario_mode",
                                                         "unknown"),
            "units": args.units,
            "ai_players": args.ai_players,
            "ai_difficulty": args.ai_difficulty,
            "handicap": args.handicap,
            "outcome": outcome,
            "episode_reward": episode_reward,
            "frame": frames,
            "opening_steps": waiting,
            "decision_steps": decisions,
            "accepted": accepted,
            "rejected": rejected,
            "commands": commands,
            "modes": modes,
            "repeats": repeats,
            "mode_legal_steps": mode_legal,
            "produce_legal_steps": mode_legal.get("PRODUCE", 0),
            "legal_item_steps": legal_item_steps,
            "mean_legal_items": (round(legal_item_total / max(1, decisions), 2)),
            "modes_when_produce_legal": modes_when_produce_legal,
            "my_hp": my_hp,
            "enemy_hp": enemy_hp,
            "money": money,
            "my_buildings": int(my_buildings),
            "my_units": my_units,
            "miners": n_miners,
            "miner_missions": miner_missions,
            "miner_loads": miner_loads,
            "own_power": list(_own_power(base)),
            "enemy_units": enemy_units,
            "enemy_structures": enemy_structures,
            "explored_cells": explored_cells,
            "total_cells": total_cells,
            "explored_ratio": explored_ratio,
            "wall_s": round(time.time() - t0, 2),
        }
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True),
                               encoding="utf-8")
        print("V2_HARNESS_RESULT policy=%s map=%s waiting=%d accepted=%d "
              "rejected=%d teacher_invalid=%d commands=%d modes=%s repeats=%s "
              "outcome=%s reward=%.3f my_hp=%.0f enemy_hp=%.0f money=%.0f "
              "units=%d buildings=%d explored=%.3f wall=%.1fs"
              % (args.policy, args.map or "instance-default", waiting,
                 accepted, rejected, invalid, commands, modes, repeats,
                 outcome, episode_reward, my_hp, enemy_hp, money, my_units,
                 int(my_buildings), explored_ratio, time.time() - t0),
              flush=True)
        print("V2_HARNESS_LEGAL_ATTR decisions=%d mode_legal=%s "
              "produce_legal=%d legal_item_steps=%d mean_legal_items=%.2f "
              "chosen_when_produce_legal=%s"
              % (decisions, mode_legal, mode_legal.get("PRODUCE", 0),
                 legal_item_steps, legal_item_total / max(1, decisions),
                 modes_when_produce_legal), flush=True)
        print("V2_HARNESS_REPORT", report_path, flush=True)
        return 0 if rejected <= max(2, args.steps // 50) else 4
    finally:
        if env is not None:
            env.close()
        spawn.write_text(original, encoding="latin-1")
        if spawnmap_backup is not None:
            (INST / "spawnmap.ini").write_bytes(spawnmap_backup)
        print("V2_HARNESS_CLEANUP spawn_restored=1 "
              "spawnmap_restored=%d" % (spawnmap_backup is not None),
              flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
