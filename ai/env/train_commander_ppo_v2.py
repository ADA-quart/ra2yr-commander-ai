"""Outcome-driven PPO fine-tune of the v2 commander on the native engine.

The BC checkpoint is the starting policy; the environment's own reward
(combat shaping + +/-5 terminal outcome) supplies the learning signal.  A
frozen copy of the BC policy acts as a KL anchor so the fine-tune keeps
emitting executable commands instead of collapsing into mask-legal noise.

One instance per process.  Use ``--instance envN`` to pick a game directory
and its websocket port; the script restores that instance's spawn.ini and
kills the game on exit.
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.distributions import Categorical  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_contract import (ACTION_HEADS, CommandMode, GroupMode,  # noqa: E402
                                    QueueKind)
from env.commander_contract_v2 import (CommanderActionV2, RepeatBin,  # noqa: E402
                                       masked_valid_v2)
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_policy_v2 import (CommanderPolicyV2,  # noqa: E402
                                     RULE_CARD_DIM, build_policy,
                                     load_model_state)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env.game_manager import kill_by_dir  # noqa: E402
from env.native_commander_adapter import (NativeCommanderAdapter,  # noqa: E402
                                          NativeCommanderAdapterV2)
from env.ra2_env import RA2Env  # noqa: E402

HEADS = ("mode", "group", "unit_slot", "target_slot", "target_cell",
         "item_id", "queue", "repeat")
# These are the network head widths, not the adapter mask widths: the policy
# picks a 64x64 coarse cell and the sampler resolves it to a legal fine cell.
MASK_SIZES = {"mode": ACTION_HEADS["mode"], "group": ACTION_HEADS["group"],
              "unit_slot": 4096,
              "target_slot": 4096, "target_cell": 64 * 64,
              "item_id": ACTION_HEADS["item_id"],
              "queue": ACTION_HEADS["queue"],
              "repeat": len(RepeatBin)}

CELL_GRID = 64

UNIT_MODES = (int(CommandMode.MOVE), int(CommandMode.ATTACK),
              int(CommandMode.DEFEND), int(CommandMode.HARVEST),
              int(CommandMode.RETURN), int(CommandMode.SCOUT),
              int(CommandMode.RETREAT), int(CommandMode.DEPLOY))
CELL_MODES = (int(CommandMode.MOVE), int(CommandMode.DEFEND),
              int(CommandMode.SCOUT), int(CommandMode.RETREAT))
ATTACK = int(CommandMode.ATTACK)
RETURN = int(CommandMode.RETURN)
PRODUCE = int(CommandMode.PRODUCE)
BUILD = int(CommandMode.BUILD)
NOOP = int(CommandMode.NOOP)
SLOT = int(GroupMode.SLOT)
ALL = int(GroupMode.ALL)

# Nearest-to-block-centre order, same resolution rule as eval_commander_v2.
CELL_OFFSETS = sorted(
    ((dy, dx) for dy in range(8) for dx in range(8)),
    key=lambda p: (p[0] - 3.5) ** 2 + (p[1] - 3.5) ** 2)


def coarse_cell_mask(fine: np.ndarray) -> np.ndarray:
    return np.asarray(fine, dtype=np.int8).reshape(512, 512).reshape(
        CELL_GRID, 8, CELL_GRID, 8).any(axis=(1, 3)).reshape(-1)


def fine_cell_for_block(fine: np.ndarray, cy: int, cx: int) -> int:
    block = np.asarray(fine, dtype=np.int8)[cy * 8:(cy + 1) * 8,
                                            cx * 8:(cx + 1) * 8]
    for dy, dx in CELL_OFFSETS:
        if block[dy, dx]:
            return int((cy * 8 + dy) * 512 + cx * 8 + dx)
    return -1


def resolve_instance(name: str) -> tuple[Path, int]:
    inst = AI / "instances" / name
    cfg_path = inst / "ra2yrcpp.json"
    if not cfg_path.exists():
        raise SystemExit("instance config not found: %s" % cfg_path)
    port = int(json.loads(cfg_path.read_text(encoding="utf-8"))["port"])
    return inst, port


def build_bundle(env: RA2Env, deployable_names=None) -> dict:
    items, kinds = catalog_from_state(env.M.state)
    type_ids = {it.pointer_self: it.item_id for it in items}
    base = NativeCommanderAdapter(
        env.fs, items=items, type_kinds=kinds,
        require_discovered=True, fair_view=True,
        deployable_names=deployable_names)
    adapter = NativeCommanderAdapterV2(base)
    encoder = CommanderObservationEncoder(
        CommanderObsConfig(max_entities=512), type_ids=type_ids)
    return {"items": {int(it.item_id): it for it in items},
            "base": base, "adapter": adapter, "encoder": encoder}


def run_opening(env: RA2Env, timeout_s: float) -> tuple[bool, int, dict]:
    env.max_steps = 10 ** 6
    t0 = time.time()
    steps = 0
    info = {}
    while not env.opening_done:
        _, _, term, trunc, info = env.step(int(Action.NOOP))
        steps += 1
        if steps % 25 == 0:
            st = env.M.state.s if env.M is not None else None
            limbo = 0
            owned = []
            if st is not None:
                limbo = sum(1 for o in st.objects
                            if getattr(o, "in_limbo", 0))
                try:
                    owned = env._owned_building_names(st)
                except Exception:
                    owned = []
            print("PPO_OPENING step=%d frame=%s limbo=%d owned=%s info=%s"
                  % (steps, getattr(st, "current_frame", 0), limbo, owned,
                     {k: str(v)[:40] for k, v in info.items()}),
                  flush=True)
        if term or trunc:
            return False, steps, info
        if time.time() - t0 > timeout_s:
            return False, steps, {"outcome": "opening-timeout"}
    return True, steps, info


def restart_env(env: RA2Env, mode: str):
    if mode == "inplace":
        try:
            return env.reset_inplace()
        except Exception as exc:  # noqa: BLE001
            print("PPO_INPLACE_FALLBACK %r" % (exc,), flush=True)
    # The DLL's StartScenario reload reuses engine state and produced matches
    # where the base was already under attack during the opening.  A fresh
    # process is the reliable path (same sequence as _process_recycle).
    try:
        env.gm.stop_game()
    except Exception:
        pass
    env._rebuild_pending = True
    return env.reset()


def _dist(logits: torch.Tensor, mask_np: np.ndarray,
          device: str) -> tuple[Categorical, torch.Tensor]:
    m = torch.from_numpy(np.asarray(mask_np, dtype=bool)).to(device)
    return Categorical(logits=logits.masked_fill(~m, -1.0e9)), m


@torch.no_grad()
def sample_action(model: CommanderPolicyV2, obs: dict, mask_raw: dict,
                  base: NativeCommanderAdapter, items: dict,
                  device: str, scenario_id: int):
    grid = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
    entities = torch.from_numpy(obs["entities"]).unsqueeze(0).to(device)
    entity_mask = torch.from_numpy(obs["entity_mask"]).unsqueeze(0).to(
        device)
    glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
    scenario = torch.tensor([scenario_id], dtype=torch.long, device=device)
    logits, value = model(grid, entities, entity_mask, glob, scenario)
    logits = {name: logits[name][0] for name in HEADS}

    out_mask: dict[str, np.ndarray] = {}
    idx: dict[str, int] = {name: 0 for name in HEADS}
    logp = torch.zeros((), device=device)
    ent = torch.zeros((), device=device)
    n_active = 0

    avail = [int(i) for i in np.nonzero(mask_raw["item_id"])[0]
             if int(i) in items]
    kinds = {iid: int(items[iid].kind) for iid in avail}
    build_ids = [i for i in avail if kinds[i] == int(QueueKind.BUILDING)]
    unit_ids = [i for i in avail if kinds[i] != int(QueueKind.BUILDING)]
    fine = np.asarray(mask_raw["target_cell"], dtype=np.int8).reshape(
        512, 512)
    coarse = coarse_cell_mask(fine)

    mode_mask = np.asarray(mask_raw["mode"], dtype=bool).copy()
    if not build_ids:
        mode_mask[BUILD] = False
    if not unit_ids:
        mode_mask[PRODUCE] = False
    if not coarse.any():
        for mode in CELL_MODES:
            mode_mask[mode] = False
    if not mode_mask.any():
        mode_mask[NOOP] = True
    out_mask["mode"] = mode_mask.astype(np.int8)
    d, _ = _dist(logits["mode"], mode_mask, device)
    mode_t = d.sample()
    mode = int(mode_t)
    logp = logp + d.log_prob(mode_t)
    ent = ent + d.entropy()
    n_active += 1
    idx["mode"] = mode

    def _none(reason: str):
        if os.environ.get("PPO_V2_DEBUG"):
            print("PPO_SAMPLE_NONE reason=%s mode=%d" % (reason, mode),
                  flush=True)
        return None

    out_mask["group"] = np.asarray(mask_raw["group"],
                                   dtype=np.int8).copy()
    out_mask["unit_slot"] = np.asarray(mask_raw["unit_slot"],
                                       dtype=np.int8).copy()
    out_mask["target_slot"] = np.asarray(mask_raw["target_slot"],
                                         dtype=np.int8).copy()
    out_mask["target_cell"] = coarse.astype(np.int8)
    out_mask["item_id"] = np.asarray(mask_raw["item_id"],
                                     dtype=np.int8).copy()
    out_mask["queue"] = np.asarray(mask_raw["queue"], dtype=np.int8).copy()
    repeat_mask = np.zeros(4, dtype=np.int8)
    repeat_mask[0] = 1
    out_mask["repeat"] = repeat_mask

    group = ALL
    unit_slot = -1
    target_slot = -1
    target_cell = -1
    item_id = -1
    queue = int(QueueKind.ANY)
    repeat = int(RepeatBin.ONCE)

    if mode in UNIT_MODES:
        gmask = np.asarray(mask_raw["group"], dtype=bool).copy()
        if not gmask.any():
            gmask[ALL] = True
        out_mask["group"] = gmask.astype(np.int8)
        d, _ = _dist(logits["group"], gmask, device)
        g_t = d.sample()
        group = int(g_t)
        logp = logp + d.log_prob(g_t)
        ent = ent + d.entropy()
        n_active += 1
        idx["group"] = group

        if group == SLOT:
            uslot_mask = np.asarray(mask_raw["unit_slot"],
                                    dtype=bool).copy()
            if not uslot_mask.any():
                return _none("unit-slot-empty")
            out_mask["unit_slot"] = uslot_mask.astype(np.int8)
            d, _ = _dist(logits["unit_slot"], uslot_mask, device)
            s_t = d.sample()
            unit_slot = int(s_t)
            logp = logp + d.log_prob(s_t)
            ent = ent + d.entropy()
            n_active += 1
            idx["unit_slot"] = unit_slot

        if mode in (ATTACK, RETURN):
            allowed = np.zeros(MASK_SIZES["target_slot"], dtype=bool)
            slots = (base.target_slots if mode == ATTACK
                     else base.refinery_slots)
            raw_tslot = np.asarray(mask_raw["target_slot"], dtype=bool)
            for slot in slots:
                if 0 <= slot < len(raw_tslot):
                    allowed[slot] = raw_tslot[slot]
            if not allowed.any():
                return _none("target-slot-empty")
            out_mask["target_slot"] = allowed.astype(np.int8)
            d, _ = _dist(logits["target_slot"], allowed, device)
            t_t = d.sample()
            target_slot = int(t_t)
            logp = logp + d.log_prob(t_t)
            ent = ent + d.entropy()
            n_active += 1
            idx["target_slot"] = target_slot

        if mode in CELL_MODES:
            d, _ = _dist(logits["target_cell"], coarse, device)
            c_t = d.sample()
            ci = int(c_t)
            cy, cx = divmod(ci, CELL_GRID)
            target_cell = fine_cell_for_block(fine, cy, cx)
            if target_cell < 0:
                return _none("cell-empty")
            logp = logp + d.log_prob(c_t)
            ent = ent + d.entropy()
            n_active += 1
            idx["target_cell"] = ci

        repeat_mask[:] = 1
        out_mask["repeat"] = repeat_mask
        d, _ = _dist(logits["repeat"], np.ones(4, dtype=bool), device)
        r_t = d.sample()
        repeat = int(r_t)
        logp = logp + d.log_prob(r_t)
        ent = ent + d.entropy()
        n_active += 1
        idx["repeat"] = repeat

    elif mode in (PRODUCE, BUILD):
        ids = build_ids if mode == BUILD else unit_ids
        if not ids:
            return _none("item-empty")
        imask = np.zeros(MASK_SIZES["item_id"], dtype=np.int8)
        imask[ids] = 1
        out_mask["item_id"] = imask
        d, _ = _dist(logits["item_id"], imask, device)
        i_t = d.sample()
        item_id = int(i_t)
        logp = logp + d.log_prob(i_t)
        ent = ent + d.entropy()
        n_active += 1
        idx["item_id"] = item_id
        kind = kinds.get(item_id, int(QueueKind.ANY))
        qmask = np.zeros(MASK_SIZES["queue"], dtype=np.int8)
        qmask[int(QueueKind.ANY)] = 1
        if 0 <= kind < MASK_SIZES["queue"]:
            qmask[kind] = 1
        out_mask["queue"] = qmask
        d, _ = _dist(logits["queue"], qmask, device)
        q_t = d.sample()
        queue = int(q_t)
        logp = logp + d.log_prob(q_t)
        ent = ent + d.entropy()
        n_active += 1
        idx["queue"] = queue

    action = CommanderActionV2(
        mode=mode, group=group, unit_slot=unit_slot,
        target_slot=target_slot, target_cell=target_cell,
        item_id=item_id, queue=queue, repeat=repeat)
    if not masked_valid_v2(mask_raw, action):
        return _none("mask-invalid")
    return {"action": action.tuple(), "mask": out_mask, "idx": idx,
            "logp": float(logp), "entropy": float(ent / max(1, n_active)),
            "value": float(value.item())}


@torch.no_grad()
def policy_value(model: CommanderPolicyV2, obs: dict, device: str,
                 scenario_id: int) -> float:
    grid = torch.from_numpy(obs["grid"]).unsqueeze(0).to(device)
    entities = torch.from_numpy(obs["entities"]).unsqueeze(0).to(device)
    entity_mask = torch.from_numpy(obs["entity_mask"]).unsqueeze(0).to(
        device)
    glob = torch.from_numpy(obs["global"]).unsqueeze(0).to(device)
    scenario = torch.tensor([scenario_id], dtype=torch.long, device=device)
    _, value = model(grid, entities, entity_mask, glob, scenario)
    return float(value.item())


def collect_episode(env: RA2Env, bundle: dict, model: CommanderPolicyV2,
                    device: str, args, deadline: float) -> tuple[list, dict]:
    base = bundle["base"]
    adapter = bundle["adapter"]
    encoder = bundle["encoder"]
    items = bundle["items"]
    limit = max(1, int(args.decision_limit))
    env.max_steps = env.steps + limit
    transitions = []
    accepted = rejected = commands = skipped = 0
    modes: dict[str, int] = {}
    last_frame = None
    nones = 0
    restart_detected = False
    terminated = False
    truncated = False
    info = {}
    outcome = "running"
    t0 = time.time()

    for step in range(limit):
        mask = adapter.observe()
        if mask is None:
            nones += 1
            if nones > 50:
                break
            _, reward, term, trunc, info = env.step(int(Action.NOOP))
            if transitions:
                transitions[-1]["reward"] += float(reward)
                transitions[-1]["done"] = bool(term or trunc)
                transitions[-1]["terminated"] = bool(term)
            if term or trunc:
                terminated, truncated = bool(term), bool(trunc)
                outcome = info.get("outcome") or "unknown"
                break
            continue
        nones = 0
        frame0 = int(base.snapshot.get("frame", 0) or 0)
        if last_frame is not None and frame0 + 1 < last_frame:
            restart_detected = True
            break
        last_frame = frame0
        # c1 could only be judged on `reward`, and reward does not say whether the
        # policy ever grew a base: an episode can end at -14 either because the
        # army died or because BUILD never landed and the match was played with the
        # five scenario buildings.  These four numbers are the cheapest way to tell
        # those apart, and none of them is in the encoded observation.
        if step % 100 == 0:
            print("PPO_STATE step=%d frame=%d money=%d bld=%d mobile=%d "
                  "term=%s"
                  % (step, frame0, int(base._money),
                     len(base.own_building_slots), len(base.mobile_slots),
                     base.snapshot.get("terminal_seq")), flush=True)
        obs = encoder.encode(base.snapshot, base.map_grid,
                             type_kinds=base.type_kinds,
                             own_house=base.own_house)
        sample = sample_action(model, obs, mask, base, items, device, 7)
        if sample is not None:
            action = CommanderActionV2.from_tuple(sample["action"])
            result = adapter.translate(action, generation=base.generation)
            if result["ok"]:
                accepted += 1
                commands += int(result["commands"])
                name = CommandMode(int(action.mode)).name
                modes[name] = modes.get(name, 0) + 1
            else:
                rejected += 1
            transitions.append({
                "obs": {k: np.asarray(v, dtype=np.float32).copy()
                        for k, v in obs.items()},
                "mask": {k: np.asarray(v, dtype=np.uint8).copy()
                         for k, v in sample["mask"].items()},
                "idx": dict(sample["idx"]),
                "action": sample["action"],
                "logp": float(sample["logp"]),
                "value": float(sample["value"]),
                "reward": 0.0, "done": False, "terminated": False,
            })
        else:
            skipped += 1
            adapter.translate(CommanderActionV2(),
                              generation=base.generation)
        _, reward, term, trunc, info = env.step(int(Action.NOOP))
        if transitions:
            transitions[-1]["reward"] += float(reward)
            transitions[-1]["done"] = bool(term or trunc)
            transitions[-1]["terminated"] = bool(term)
        terminated, truncated = bool(term), bool(trunc)
        if term or trunc:
            outcome = info.get("outcome") or "unknown"
            break
        if time.time() >= deadline:
            outcome = "budget"
            truncated = True
            if transitions:
                transitions[-1]["done"] = True
            break
        if time.time() - t0 > args.max_episode_s:
            outcome = "episode-timeout"
            truncated = True
            if transitions:
                transitions[-1]["done"] = True
            break

    last_value = 0.0
    if transitions and truncated and not terminated and not restart_detected:
        mask2 = adapter.observe()
        if mask2 is not None:
            obs2 = encoder.encode(base.snapshot, base.map_grid,
                                  type_kinds=base.type_kinds,
                                  own_house=base.own_house)
            last_value = policy_value(model, obs2, device, 7)

    reward_sum = float(sum(t["reward"] for t in transitions))
    stats = {
        "outcome": outcome, "episode_reward": reward_sum,
        "decisions": len(transitions), "accepted": accepted,
        "rejected": rejected, "commands": commands, "skipped": skipped,
        "modes": modes, "wall_s": round(time.time() - t0, 1),
        "bootstrap_value": round(last_value, 4),
        "restart_detected": restart_detected,
        "frame": int(info.get("frame", 0) or 0),
    }
    return transitions, stats


def masked_head_logp(logits: dict, masks: dict, idx: dict, activity: dict):
    b = logits["mode"].shape[0]
    logp = torch.zeros(b, device=logits["mode"].device)
    ent = torch.zeros_like(logp)
    cnt = torch.zeros(b, device=logits["mode"].device)
    for name in HEADS:
        m = masks[name]
        valid = activity[name] & m.any(dim=1)
        dist = Categorical(logits=logits[name].masked_fill(~m, -1.0e9))
        lp = dist.log_prob(idx[name])
        e = dist.entropy()
        logp = logp + torch.where(valid, lp, torch.zeros_like(lp))
        ent = ent + torch.where(valid, e, torch.zeros_like(e))
        cnt = cnt + valid.to(logp.dtype)
    return logp, ent, cnt


def masked_kl(logits: dict, ref_logits: dict, masks: dict,
              activity: dict) -> torch.Tensor:
    total = torch.zeros((), device=logits["mode"].device)
    count = 0
    for name in HEADS:
        m = masks[name]
        valid = activity[name] & m.any(dim=1)
        if not bool(valid.any()):
            continue
        p = logits[name].masked_fill(~m, -1.0e9).log_softmax(-1)
        q = ref_logits[name].masked_fill(~m, -1.0e9).log_softmax(-1)
        kl = (p.exp() * (p - q)).sum(-1)
        total = total + kl[valid].sum()
        count += int(valid.sum())
    return total / max(1, count)


def activity_from_actions(mode: torch.Tensor,
                          group: torch.Tensor) -> dict[str, torch.Tensor]:
    unit = torch.zeros_like(mode, dtype=torch.bool)
    for value in UNIT_MODES:
        unit |= mode == value
    cell = torch.zeros_like(unit)
    for value in CELL_MODES:
        cell |= mode == value
    prod = (mode == PRODUCE) | (mode == BUILD)
    return {
        "mode": torch.ones_like(unit),
        "group": unit,
        "unit_slot": unit & (group == SLOT),
        "target_slot": (mode == ATTACK) | (mode == RETURN),
        "target_cell": cell,
        "item_id": prod,
        "queue": prod,
        "repeat": unit,
    }


def ppo_update(model: CommanderPolicyV2, bc_model, optimizer,
               transitions: list, last_value: float, args,
               device: str, value_only: bool = False) -> dict:
    n = len(transitions)
    if n < 4:
        return {}
    rewards = np.asarray([t["reward"] for t in transitions], dtype=np.float32)
    values = np.asarray([t["value"] for t in transitions], dtype=np.float32)
    dones = np.asarray([t["done"] for t in transitions], dtype=bool)
    adv = np.zeros(n, dtype=np.float32)
    last = 0.0
    for t in reversed(range(n)):
        next_v = last_value if t == n - 1 else float(values[t + 1])
        nonterm = 0.0 if dones[t] else 1.0
        delta = rewards[t] + args.gamma * next_v * nonterm - values[t]
        last = delta + args.gamma * args.lam * nonterm * last
        adv[t] = last
    returns = adv + values
    scale = float(args.reward_scale)
    adv = adv * scale
    returns = returns * scale
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    batch = {
        "grid": torch.from_numpy(np.stack(
            [t["obs"]["grid"] for t in transitions])).to(device),
        "entities": torch.from_numpy(np.stack(
            [t["obs"]["entities"] for t in transitions])).to(device),
        "entity_mask": torch.from_numpy(np.stack(
            [t["obs"]["entity_mask"] for t in transitions])).to(device),
        "global": torch.from_numpy(np.stack(
            [t["obs"]["global"] for t in transitions])).to(device),
        "scenario": torch.full((n,), 7, dtype=torch.long, device=device),
        "mask": {h: torch.from_numpy(np.stack(
            [t["mask"][h] for t in transitions]).astype(np.uint8)).to(
                device).bool() for h in HEADS},
        "idx": {h: torch.tensor([t["idx"][h] for t in transitions],
                                dtype=torch.long, device=device)
                for h in HEADS},
    }
    batch["activity"] = activity_from_actions(batch["idx"]["mode"],
                                              batch["idx"]["group"])
    old_logp = torch.tensor([t["logp"] for t in transitions],
                            dtype=torch.float32, device=device)
    adv_t = torch.from_numpy(adv).to(device)
    ret_t = torch.from_numpy(returns).to(device)

    metrics = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl_bc": 0.0,
               "approx_kl": 0.0, "clip_frac": 0.0, "gnorm": 0.0}
    updates = 0
    model.train()
    frozen = []
    if value_only:
        # The BC checkpoint has an untrained value head, but the trunk is
        # shared with the policy: fitting the value through the trunk moves
        # the policy before PPO starts (measured as kl_bc 0.075 on ep2 of
        # the 2026-10-20 P0 run).  Warm up the value head alone.
        for name, p in model.named_parameters():
            if not name.startswith("value."):
                p.requires_grad_(False)
                frozen.append(p)
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, args.minibatch):
            sel = perm[start:start + args.minibatch]
            mb = {k: (v[sel] if torch.is_tensor(v) else v)
                  for k, v in batch.items()}
            sub_idx = {h: batch["idx"][h][sel] for h in HEADS}
            sub_act = {h: batch["activity"][h][sel] for h in HEADS}
            sub_mask = {h: batch["mask"][h][sel] for h in HEADS}
            logits, value = model(mb["grid"], mb["entities"],
                                  mb["entity_mask"], mb["global"],
                                  mb["scenario"])
            v_loss = F.smooth_l1_loss(value.squeeze(-1), ret_t[sel])
            kl_bc = torch.zeros((), device=device)
            if value_only:
                pi_loss = torch.zeros((), device=device)
                ent_mean = torch.zeros((), device=device)
                approx_kl = clip_frac = 0.0
                loss = args.value_coef * v_loss
            else:
                logp, ent_sum, cnt = masked_head_logp(
                    logits, sub_mask, sub_idx, sub_act)
                ratio = torch.exp(logp - old_logp[sel])
                a = adv_t[sel]
                surr1 = ratio * a
                surr2 = ratio.clamp(1.0 - args.clip,
                                    1.0 + args.clip) * a
                pi_loss = -torch.min(surr1, surr2).mean()
                ent_mean = ent_sum.sum() / cnt.sum().clamp_min(1.0)
                loss = pi_loss + args.value_coef * v_loss - \
                    args.entropy * ent_mean
                if bc_model is not None and args.bc_kl > 0:
                    with torch.no_grad():
                        ref_logits, _ = bc_model(
                            mb["grid"], mb["entities"],
                            mb["entity_mask"], mb["global"],
                            mb["scenario"])
                    kl_bc = masked_kl(logits, ref_logits, sub_mask,
                                      sub_act)
                    loss = loss + args.bc_kl * kl_bc
                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - ratio.log()).mean())
                    clip_frac = float(((ratio - 1.0).abs()
                                       > args.clip).float().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0)
            optimizer.step()
            metrics["pi"] += float(pi_loss.detach())
            metrics["v"] += float(v_loss.detach())
            metrics["ent"] += float(ent_mean.detach())
            metrics["kl_bc"] += float(kl_bc.detach())
            metrics["approx_kl"] += approx_kl
            metrics["clip_frac"] += clip_frac
            metrics["gnorm"] += float(gnorm)
            updates += 1
    for p in frozen:
        p.requires_grad_(True)
    model.eval()
    if updates:
        for key in metrics:
            metrics[key] /= updates
    metrics["updates"] = updates
    metrics["samples"] = n
    metrics["adv_mean"] = float(adv.mean())
    metrics["adv_std"] = float(adv.std())
    return metrics


def save_checkpoint(model: CommanderPolicyV2, path: Path, args,
                    episodes: int, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "global_dim": int(model.global_dim),
        "heads": list(HEADS),
        "scenario_mode": "none",
        "ppo": {
            "init": str(args.init),
            "episodes": int(episodes),
            "lr": float(args.lr),
            "bc_kl": float(args.bc_kl),
            "entropy": float(args.entropy),
            "decision_limit": int(args.decision_limit),
            "last_update": metrics,
        },
    }
    card = getattr(model, "rule_card", None)
    if card is not None:
        # `build_policy` reads the card from these top-level keys, not from the
        # buffers inside `model`: a PPO checkpoint of a card-trained policy
        # without them would be rebuilt card-less and every item-head tensor
        # would land in `fresh`.
        payload["rule_card"] = card.detach().cpu()
        # fix round R1: no `rule_card_known` -- the model carries no such
        # buffer; the all-zero-unknown invariant lives in load_rule_card.
        payload["rule_card_dim"] = int(RULE_CARD_DIM)
    torch.save(payload, path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True,
                    help="BC checkpoint to fine-tune")
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--decision-limit", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=45.0)
    ap.add_argument("--max-episodes", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.001)
    ap.add_argument("--bc-kl", type=float, default=0.1)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--value-warmup-episodes", type=int, default=1,
                    help="episodes whose update trains only the value head")
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--restart-mode", default="process",
                    choices=["process", "inplace"],
                    help="'process' relaunches the game between episodes; "
                         "'inplace' uses the DLL StartScenario reload")
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--max-episode-s", type=float, default=600.0)
    ap.add_argument("--out", default=str(AI / "runs" /
                                         "commander_ppo_v2_pilot.pt"))
    ap.add_argument("--log", default=str(AI / "runs" /
                                         "ppo_v2_pilot.jsonl"))
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    out_path = Path(args.out)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = log_path.open("a", encoding="utf-8")
    env = None

    def emit(record: dict) -> None:
        logf.write(json.dumps(record, sort_keys=True) + "\n")
        logf.flush()

    try:
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty",
                           str(args.ai_difficulty))
        scenario = set_handicap(scenario, args.handicap)
        spawn.write_text(scenario, encoding="latin-1")

        ckpt = torch.load(args.init, map_location="cpu", weights_only=True)
        model = build_policy(ckpt, global_dim=int(ckpt["global_dim"]))
        report = load_model_state(model, ckpt["model"])
        if report["resized"] or report["fresh"]:
            print("PPO_INIT_RESIZE resized=%s fresh=%s"
                  % (report["resized"], report["fresh"]), flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        bc_model = None
        if args.bc_kl > 0:
            bc_model = build_policy(ckpt, global_dim=int(ckpt["global_dim"]))
            load_model_state(bc_model, ckpt["model"])
            bc_model.to(device).eval()
            for p in bc_model.parameters():
                p.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        env = RA2Env(port=port, game_dir=str(inst),
                     frame_skip=max(1, args.frame_skip),
                     poll_frequency=5, move_cooldown=4,
                     max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        print("PPO_START instance=%s port=%d device=%s init=%s "
              "minutes=%.1f limit=%d units=%d ai=%d handicap=%d "
              "bc_kl=%.3f entropy=%.3f lr=%g"
              % (args.instance, port, device, args.init, args.minutes,
                 args.decision_limit, args.units, args.ai_difficulty,
                 args.handicap, args.bc_kl, args.entropy, args.lr),
              flush=True)
        emit({"event": "start", "instance": args.instance, "port": port,
              "device": device, "init": args.init, "minutes": args.minutes,
              "decision_limit": args.decision_limit})

        deadline = time.time() + args.minutes * 60.0
        first = True
        episodes = 0
        wins = losses = 0
        consecutive_fail = 0
        while episodes < args.max_episodes and time.time() < deadline:
            try:
                if first:
                    env.reset()
                    first = False
                else:
                    restart_env(env, args.restart_mode)
                if env.fs is None:
                    raise RuntimeError("fastbridge unavailable")
                ok, open_steps, open_info = run_opening(
                    env, min(args.opening_timeout,
                             max(1.0, deadline - time.time())))
                if not ok:
                    print("PPO_OPENING_FAIL steps=%d info=%s"
                          % (open_steps,
                             {k: str(v)[:60] for k, v in open_info.items()}),
                          flush=True)
                    emit({"event": "opening_fail", "steps": open_steps,
                          "info": {k: str(v)[:120]
                                   for k, v in open_info.items()}})
                    consecutive_fail += 1
                    if consecutive_fail >= 3:
                        print("PPO_ABORT opening failures", flush=True)
                        break
                    continue
                consecutive_fail = 0
                bundle = build_bundle(env)
                print("PPO_EPISODE_START ep=%d opening_steps=%d frame=%s"
                      % (episodes, open_steps,
                         open_info.get("frame")), flush=True)
                transitions, stats = collect_episode(
                    env, bundle, model, device, args, deadline)
                metrics = {}
                if len(transitions) >= 8:
                    metrics = ppo_update(
                        model, bc_model, optimizer, transitions,
                        stats["bootstrap_value"], args, device,
                        value_only=episodes < args.value_warmup_episodes)
                    save_checkpoint(model, out_path, args, episodes + 1,
                                    metrics)
                episodes += 1
                if stats["outcome"] == "win":
                    wins += 1
                elif stats["outcome"] == "loss":
                    losses += 1
                record = {"event": "episode", "ep": episodes,
                          "opening_steps": open_steps,
                          "wins": wins, "losses": losses, **stats,
                          "update": metrics}
                emit(record)
                print("PPO_EPISODE ep=%d outcome=%s reward=%.2f dec=%d "
                      "acc=%d rej=%d modes=%s update=%s bootstrap=%.3f "
                      "wall=%.0fs"
                      % (episodes, stats["outcome"],
                         stats["episode_reward"], stats["decisions"],
                         stats["accepted"], stats["rejected"],
                         stats["modes"], {
                             k: round(v, 4) for k, v in metrics.items()
                             if k in ("pi", "v", "ent", "kl_bc",
                                      "approx_kl", "clip_frac")},
                         stats["bootstrap_value"], stats["wall_s"]),
                      flush=True)
                if metrics:
                    print("PPO_UPDATE ep=%d %s"
                          % (episodes, " ".join(
                              "%s=%.4f" % (k, v) for k, v in metrics.items()
                              if isinstance(v, float))), flush=True)
                if time.time() >= deadline:
                    print("PPO_BUDGET_REACHED episodes=%d" % episodes,
                          flush=True)
                    break
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                emit({"event": "error", "ep": episodes,
                      "error": repr(exc)})
                consecutive_fail += 1
                if consecutive_fail >= 3:
                    print("PPO_ABORT consecutive errors", flush=True)
                    break

        save_checkpoint(model, out_path, args, episodes, {})
        print("PPO_DONE episodes=%d wins=%d losses=%d out=%s"
              % (episodes, wins, losses, out_path), flush=True)
        emit({"event": "done", "episodes": episodes, "wins": wins,
              "losses": losses, "out": str(out_path)})
        return 0
    finally:
        try:
            if env is not None:
                env.close()
        except BaseException:
            pass
        try:
            if env is not None and env.fs is not None:
                env.fs.close()
        except BaseException:
            pass
        try:
            spawn.write_text(original, encoding="latin-1")
        except BaseException:
            pass
        try:
            kill_by_dir(inst)
        except BaseException:
            pass
        logf.close()
        print("PPO_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
