"""Short Native closed-loop check for a v2 spatial commander checkpoint."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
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
from pyra2yr.manager import Manager  # noqa: E402

from env.commander_contract import (CommandMode, GroupMode,  # noqa: E402
                                    QueueKind)
from env.commander_contract_v2 import (CommanderActionV2,  # noqa: E402
                                       masked_valid_v2)
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_policy_v2 import (build_policy,  # noqa: E402
                                     load_model_state)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.actions import ActionExecutor  # noqa: E402
from env.faststate import FastState  # noqa: E402
from env.game_manager import (GameManager, hidden_desktop_startupinfo,  # noqa: E402
                              kill_by_dir, wait_for_match_async)
from env.native_commander_adapter import (NativeCommanderAdapter,  # noqa: E402
                                          NativeCommanderAdapterV2)

INST = AI / "instances" / "env127"
PORT = 14648


def resolve_instance(name: str) -> tuple[Path, int]:
    """The same per-instance port lookup the trainer uses.

    This file used to hardcode env127:14648, which meant an evaluation could only
    ever occupy one of the four instances -- and the goal's judging batch is four
    matches in parallel.
    """
    inst = AI / "instances" / name
    cfg = inst / "ra2yrcpp.json"
    if not cfg.exists():
        raise SystemExit("instance config not found: %s" % cfg)
    return inst, int(json.loads(cfg.read_text(encoding="utf-8"))["port"])


def _masked_pick(v: np.ndarray, m: np.ndarray, sample: bool) -> int:
    """Argmax or sample from a masked head."""
    if not m.any():
        return -1
    masked = np.where(m, v, -1e9)
    if not sample:
        return int(np.argmax(masked))
    z = masked - masked.max()
    p = np.exp(z)
    p /= p.sum()
    return int(np.random.choice(len(p), p=p))


def choose(model, obs, mask, device, scenario_id: int, item_kinds=None,
           sample: bool = False):
    """Pick one contract-v2 action; heads are kept mutually consistent.

    ``item_kinds`` maps item_id -> QueueKind.  When present, BUILD only
    considers building items and PRODUCE only considers non-building items;
    without it the two heads disagree on ~half of the decisions and the
    adapter rejects every mismatched order.
    """
    grid = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
    entities = torch.from_numpy(obs["entities"]).unsqueeze(0).to(device)
    entity_mask = torch.from_numpy(obs["entity_mask"]).unsqueeze(0).to(device)
    glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
    with torch.no_grad():
        scenario = torch.tensor([scenario_id], dtype=torch.long,
                                device=device)
        logits, _ = model(grid, entities, entity_mask, glob, scenario)
    values = {}
    for name in ("mode", "group", "unit_slot", "target_slot",
                 "item_id", "queue", "repeat"):
        m = np.asarray(mask[name], dtype=bool)
        v = logits[name][0].detach().cpu().numpy()
        values[name] = _masked_pick(v, m, sample)
    mode = values["mode"]
    group = values["group"]
    item_id = -1
    queue = values["queue"]
    if mode in (int(CommandMode.PRODUCE), int(CommandMode.BUILD)):
        m = np.asarray(mask["item_id"], dtype=bool).copy()
        want_building = mode == int(CommandMode.BUILD)
        if item_kinds is not None:
            for iid, kind in item_kinds.items():
                if (int(kind) == int(QueueKind.BUILDING)) != want_building:
                    if 0 <= int(iid) < len(m):
                        m[int(iid)] = False
        v = logits["item_id"][0].detach().cpu().numpy()
        item_id = _masked_pick(v, m, sample)
        if item_id < 0:
            mode = int(CommandMode.NOOP)
        else:
            kind = (int(item_kinds[item_id])
                    if item_kinds is not None and item_id in item_kinds
                    else None)
            if kind is not None and queue not in (int(QueueKind.ANY), kind):
                queue = kind
    target_slot = (values["target_slot"] if mode in (
        int(CommandMode.ATTACK), int(CommandMode.RETURN)) else -1)
    # The policy head is a 64x64 coarse joint grid. A coarse block's center is
    # often not itself a legal cell, so resolve it to the nearest legal fine
    # cell inside the chosen block. Only modes that consume coordinates set
    # one; ATTACK uses its object target first and falls back to a cell.
    target_cell = -1
    needs_cell = mode in (int(CommandMode.MOVE), int(CommandMode.DEFEND),
                          int(CommandMode.SCOUT), int(CommandMode.RETREAT))
    if needs_cell or (mode == int(CommandMode.ATTACK)
                      and target_slot < 0):
        fine = np.asarray(mask["target_cell"], dtype=bool).reshape(512, 512)
        cm = fine.reshape(64, 8, 64, 8).any(axis=(1, 3))
        cv = logits["target_cell"][0].detach().cpu().numpy().reshape(64, 64)
        if cm.any():
            cflat = cv.reshape(-1)
            block_idx = _masked_pick(cflat, cm.reshape(-1), sample)
            cy, cx = np.unravel_index(block_idx, (64, 64))
            block = fine[cy * 8:(cy + 1) * 8, cx * 8:(cx + 1) * 8]
            ys, xs = np.nonzero(block)
            if len(ys):
                k = int(np.argmin((ys - 3.5) ** 2 + (xs - 3.5) ** 2))
                target_cell = int((cy * 8 + ys[k]) * 512 + cx * 8 + xs[k])
    action = CommanderActionV2(
        mode=mode, group=group,
        unit_slot=values["unit_slot"] if group == int(GroupMode.SLOT) else -1,
        target_slot=target_slot,
        target_cell=target_cell,
        item_id=item_id,
        queue=queue,
        repeat=values["repeat"],
    )
    return action


async def main() -> int:
    global INST, PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--state-every", type=int, default=100,
                    help="print one EVAL_STATE line per N decisions")
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=2)
    ap.add_argument("--handicap", type=int, default=2)
    ap.add_argument("--scenario", default="none",
                    choices=["none", "low_army_defend",
                             "visible_enemy_attack", "no_enemy_harvest",
                             "loaded_return", "base_threat",
                             "produce_build", "scout"],
                    help="scenario id fed to the policy; 'none' uses the "
                         "unknown id (7) for deployment-style evaluation")
    args = ap.parse_args()
    INST, PORT = resolve_instance(args.instance)
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    gm = GameManager(game_dir=INST, ws_port=PORT)
    M = fs = None
    try:
        c = torch.load(args.model, map_location="cpu", weights_only=True)
        model = build_policy(c, global_dim=int(c["global_dim"]))
        report = load_model_state(model, c["model"])
        if report["resized"] or report["fresh"]:
            print("V2_EVAL_RESIZE resized=%s fresh=%s"
                  % (report["resized"], report["fresh"]), flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty",
                           str(args.ai_difficulty))
        scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("COMMANDER_V2_EVAL_STARTED", proc.pid, flush=True)
        M = Manager(address="127.0.0.1", port=PORT)
        M.poll_frequency = 5
        M.start()
        if not await wait_for_match_async(timeout=300, ws_port=PORT,
                                          manager=M):
            return 2
        items, kinds = catalog_from_state(M.state)
        type_ids = {it.pointer_self: it.item_id for it in items}
        fs = FastState(PORT)
        if not fs.open(30):
            return 3
        # Mask parity with the collector (dagger_commander.py:242): without the
        # PrerequisiteGroups table `_prerequisites_met` skips every negative
        # group, so Power Plant / Barracks / War Factory read as buildable from
        # an empty base and the engine silently refuses each press.  That is how
        # a free run reached accepted=1500 rejected=0 commands=72 with money
        # frozen at Credits -- a dead-button storm counted as a clean episode.
        sc = M.state.sc
        pmap = sc.prerequisite_map if sc.has_initials() else None
        base = NativeCommanderAdapter(
            fs, items=items, type_kinds=kinds,
            require_discovered=True, fair_view=True,
            prerequisite_map=pmap)
        adapter = NativeCommanderAdapterV2(base)
        encoder = CommanderObservationEncoder(
            CommanderObsConfig(max_entities=512), type_ids=type_ids)
        accepted = rejected = commands = 0
        from env.commander_teacher import Scenario
        scenario_id = (7 if args.scenario == "none"
                       else int(Scenario[args.scenario.upper()]))
        print("COMMANDER_V2_EVAL_SCENARIO name=%s id=%d ckpt_mode=%s"
              % (args.scenario, scenario_id,
                 c.get("scenario_mode", "unknown")), flush=True)
        modes = {}
        # Buildings this evaluation bought but never got onto the map.  Without
        # this the harness could only ever be played with the scenario's opening
        # structures: every PRODUCE-a-building press paid for the item, sent it to
        # limbo and left it there, so an eval score was a measure of the queue, not
        # of the policy.  ra2_env.py:745 does the same every 12 steps on the loop
        # that owns the client, which here is this very loop -- no crossing.
        executor = ActionExecutor(M)
        placed = 0
        term_seq = 0
        outcome = "none"
        last_frame = None
        stall = 0
        t0 = time.time()
        for step in range(args.steps):
            mask = adapter.observe()
            if mask is None:
                await asyncio.sleep(0.02)
                continue
            frame0 = int(base.snapshot.get("frame", 0) or 0)
            if frame0 + 1 < (last_frame or 0):
                # The scenario reloaded underneath us: the match never happened.
                print("EVAL_RESTART step=%d frame=%d prev=%d outcome=%s"
                      % (step, frame0, last_frame, outcome), flush=True)
                outcome = "restart"
                break
            if frame0 == last_frame:
                stall += 1
            else:
                stall = 0
            last_frame = frame0
            if stall >= 25:
                # A frame that never advances is a dead game process, and counting
                # its frozen decisions is what turned teacher_build2 into a void
                # batch.
                print("EVAL_DEAD_INSTANCE step=%d frame=%d stalled=%d "
                      "outcome=%s" % (step, frame0, stall, outcome), flush=True)
                outcome = "dead"
                break
            seq_now = int(base.snapshot.get("terminal_seq", 0) or 0)
            if seq_now > term_seq:
                kind = int(base.snapshot.get("terminal_kind", 0) or 0)
                outcome = "win" if kind == 2 else "loss"
                print("EVAL_TERMINAL step=%d frame=%d kind=%d verdict=%s"
                      % (step, frame0, kind, outcome), flush=True)
                break
            if step % 12 == 0:
                try:
                    placed += await asyncio.wait_for(
                        executor.place_pending(M.state.s), timeout=6)
                except Exception as exc:               # noqa: BLE001
                    print("EVAL_PLACE_ERR step=%d %s: %s"
                          % (step, type(exc).__name__, str(exc)[:80]),
                          flush=True)
            if step % max(1, args.state_every) == 0:
                print("EVAL_STATE step=%d frame=%d money=%d bld=%d mobile=%d "
                      "placed=%d"
                      % (step, frame0, int(base._money),
                         len(base.own_building_slots), len(base.mobile_slots),
                         placed), flush=True)
            if step == 0 and not base.own_building_slots:
                # This script launches the match by hand and never runs the
                # scripted opening RA2Env does, so the house still holds an
                # undeployed MCV: with no con-yard nothing is producible, money
                # sits at Credits for the whole run, and every mode histogram is
                # a measurement of an opening that was never available.  The
                # corpus has no such state, so the checkpoint cannot be scored
                # here -- use eval_commander_v2_harness.py, which waits for
                # opening_done before it lets the policy drive.
                print("EVAL_NO_BASE step=0 money=%d mobile=%d "
                      "action=use eval_commander_v2_harness.py (it runs the "
                      "scripted opening before decisions)"
                      % (int(base._money), len(base.mobile_slots)), flush=True)
                return 5
            obs = encoder.encode(base.snapshot, base.map_grid,
                                 type_kinds=base.type_kinds,
                                 own_house=base.own_house)
            action = choose(model, obs, mask, device, scenario_id,
                            item_kinds={it.item_id: int(it.kind)
                                        for it in items})
            if not masked_valid_v2(mask, action):
                action = CommanderActionV2()
            result = adapter.translate(action, generation=base.generation)
            if result["ok"]:
                accepted += 1
                commands += int(result["commands"])
                modes[CommandMode(int(action.mode)).name] = \
                    modes.get(CommandMode(int(action.mode)).name, 0) + 1
            else:
                rejected += 1
            await asyncio.sleep(0.02)
        print("COMMANDER_V2_EVAL_RESULT accepted=%d rejected=%d commands=%d "
              "modes=%s wall=%.1fs"
              % (accepted, rejected, commands, modes, time.time() - t0),
              flush=True)
        print("EVAL_OUTCOME instance=%s steps=%d outcome=%s bld=%d money=%d "
              "placed=%d"
              % (args.instance, step + 1, outcome,
                 len(base.own_building_slots), int(base._money), placed),
              flush=True)
        if outcome == "win":
            return 0
        return 0 if rejected <= max(2, args.steps // 50) else 4
    finally:
        try:
            if M is not None:
                await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass
        if fs is not None:
            fs.close()
        spawn.write_text(original, encoding="latin-1")
        kill_by_dir(INST)
        gm.stop_tunnel()
        print("COMMANDER_V2_EVAL_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
