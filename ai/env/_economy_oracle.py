"""Hidden env127 economy/mission oracle for the extended native schema.

This is a one-shot smoke test, not a training entry point:

  * scripted NOOP opening builds refinery + miner;
  * verify cargo/ore/power/factory fields in FastState;
  * dispatch native Harvest=10 then Return=12 through the command ring;
  * sample cargo and money changes;
  * always stop the game and tunnel.

Run explicitly with::

  python -u env/_economy_oracle.py --game-dir instances/env127 --port 14648
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")
os.environ.setdefault("RA2YRCPP_FASTLOOP", "1")

from env.actions import Action  # noqa: E402
from env.faststate import FastState  # noqa: E402
from env.native_adapter import (HARVEST, RETURN, NativeTensorAdapter,  # noqa: E402
                                build_type_commands)
from env.ra2_env import RA2Env  # noqa: E402
from env.tensor_core import load_type_specs  # noqa: E402


def _house_maps(snap):
    hs = np.asarray(snap["houses"])
    current = next((i for i in range(len(hs))
                    if int(hs[i, 4]) & 2), None)
    if current is None:
        raise RuntimeError("no current-player house")
    current_ptr = int(hs[current, 0])
    return {int(hs[i, 0]): (0 if int(hs[i, 0]) == current_ptr else 1)
            for i in range(len(hs))}


def _object_row(snap, pointer: int):
    objs = np.asarray(snap["objects"])
    rows = np.flatnonzero(objs[:, 0] == int(pointer))
    return (int(rows[0]), objs) if rows.size else (-1, objs)


def _money(snap, house_ptr: int) -> float:
    hs = np.asarray(snap["houses"])
    rows = np.flatnonzero(hs[:, 0] == int(house_ptr))
    return float(hs[int(rows[0]), 1]) if rows.size else 0.0


def _slot_for(adapter: NativeTensorAdapter, pointer: int) -> int:
    return next(i for i, p in enumerate(adapter.slot_pointers)
                if int(p) == int(pointer))


def _wait_for_economy(env: RA2Env, max_steps: int):
    specs = load_type_specs(
        AI / "env" / "tensor_rules.playable.manifest.json")
    commands, missing = build_type_commands(env.M.state, specs)
    if not commands:
        raise RuntimeError("native type catalog is empty")
    type_map = {int(cmd.pointer_self): tid
                for tid, cmd in commands.items()}
    cm_type = next((int(cmd.pointer_self) for tid, cmd in commands.items()
                    if specs[tid].section == "CMIN"), 0)
    rf_type = next((int(cmd.pointer_self) for tid, cmd in commands.items()
                    if specs[tid].section == "GAREFN"), 0)
    if not cm_type or not rf_type:
        raise RuntimeError("CMIN/GAREFN missing from native catalog")
    statuses: Counter[str] = Counter()
    last = {}
    for step in range(1, max_steps + 1):
        _, _, term, trunc, info = env.step(Action.NOOP)
        status = info.get("opening") or info.get("msg")
        if status:
            statuses[str(status)] += 1
        snap = env.fs.read() if env.fs is not None else None
        if snap is not None:
            objs = np.asarray(snap["objects"])
            cm = np.flatnonzero((objs[:, 1] == cm_type) &
                                (objs[:, 6] & 1) & (objs[:, 5] > 0))
            rf = np.flatnonzero((objs[:, 1] == rf_type) &
                                (objs[:, 6] & 1) & (objs[:, 5] > 0))
            if cm.size and rf.size:
                print("ECONOMY_READY step=%d frame=%d cm=%d rf=%d "
                      "type_map=%d missing=%d"
                      % (step, int(snap["frame"]), int(cm[0]), int(rf[0]),
                         len(type_map), len(missing)), flush=True)
                return snap, type_map, commands, int(objs[cm[0], 0]), \
                    int(objs[rf[0], 0]), statuses
            if step % 100 == 0:
                print("opening step=%d frame=%d cm=%d rf=%d last=%s"
                      % (step, int(snap["frame"]), cm.size, rf.size,
                         status), flush=True)
        if term or trunc:
            break
    raise RuntimeError("CMIN/GAREFN did not appear; statuses=%s"
                       % dict(statuses))


def _sample(fs: FastState, cm_ptr: int, rf_ptr: int, seconds: float,
            label: str):
    end = time.time() + seconds
    rows = []
    while time.time() < end:
        snap = fs.read()
        if snap is None:
            time.sleep(0.5)
            continue
        ci, objs = _object_row(snap, cm_ptr)
        ri, _ = _object_row(snap, rf_ptr)
        if ci >= 0:
            cm = objs[ci]
            rows.append((
                int(snap["frame"]),
                float(snap["cargo"][ci]),
                int(cm[10]),
                int(cm[5]),
                _money(snap, int(cm[2])),
                int(objs[ri, 5]) if ri >= 0 else -1,
                int(snap["object_ext_flags"][ci]),
            ))
        time.sleep(1.0)
    compact = [rows[0]] if rows else []
    for row in rows[1:]:
        if row != compact[-1]:
            compact.append(row)
    print("%s samples=%d transitions=%d" %
          (label, len(rows), len(compact)), flush=True)
    for row in compact[:20]:
        print("%s_ROW frame=%d cargo=%.3f mission=%d hp=%d money=%.0f "
              "rf_hp=%d flags=%d" % ((label,) + row), flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env127"))
    ap.add_argument("--port", type=int, default=14648)
    ap.add_argument("--open-steps", type=int, default=900)
    args = ap.parse_args()

    env = RA2Env(
        port=args.port,
        game_dir=str(Path(args.game_dir).resolve()),
        frame_skip=10,
        poll_frequency=30,
        move_cooldown=4,
        max_steps=args.open_steps,
    )
    try:
        env.reset()
        snap, type_map, commands, cm_ptr, rf_ptr, statuses = \
            _wait_for_economy(env, args.open_steps)
        specs = load_type_specs(
            AI / "env" / "tensor_rules.playable.manifest.json")
        houses = _house_maps(snap)
        grid = env.fs.read_map_grid()
        if grid is None:
            raise RuntimeError("native map grid unavailable")
        adapter = NativeTensorAdapter(
            env.fs, specs, type_map, houses, type_commands=commands,
            max_entities=4096, device="cpu")
        adapter.observe()
        state = adapter.core.state
        cm_slot = _slot_for(adapter, cm_ptr)
        rf_slot = _slot_for(adapter, rf_ptr)
        ore_max = float(state.ore[0].max())
        print("SCHEMA power=%.3f cargo=%.3f ore_max=%.1f "
              "cm_slot=%d rf_slot=%d power_out=%.1f power_drain=%.1f"
              % (float(state.power_ratio[0, 0]), float(state.cargo[0, cm_slot]),
                 ore_max, cm_slot, rf_slot,
                 float(state.power_out[0, 0]),
                 float(state.power_drain[0, 0])), flush=True)
        if ore_max <= 0.0:
            raise RuntimeError("no tiberium_value in current map grid")
        n = int(adapter.cfg.max_entities)
        act = torch.zeros((1, n), dtype=torch.long)
        move = torch.zeros((1, n, 2), dtype=torch.float32)
        target = torch.full((1, n), -1, dtype=torch.long)
        build = torch.full((1, adapter.cfg.players), -1,
                          dtype=torch.long)
        act[0, cm_slot] = HARVEST
        seq1 = adapter.dispatch(act, move, target, build)
        print("HARVEST dispatch", seq1,
              "ring", env.fs.command_stats(), flush=True)
        _sample(env.fs, cm_ptr, rf_ptr, 25.0, "HARVEST")
        adapter.observe()
        state = adapter.core.state
        cm_slot = _slot_for(adapter, cm_ptr)
        cargo = float(state.cargo[0, cm_slot])
        if cargo <= 1e-3:
            raise RuntimeError("cargo did not increase; mission path failed")
        money_before = float(state.money[0, 0])
        act.zero_()
        act[0, cm_slot] = RETURN
        seq2 = adapter.dispatch(act, move, target, build)
        print("RETURN dispatch", seq2,
              "ring", env.fs.command_stats(), flush=True)
        _sample(env.fs, cm_ptr, rf_ptr, 25.0, "RETURN")
        snap2 = env.fs.read()
        _, objs2 = _object_row(snap2, cm_ptr)
        ci, _ = _object_row(snap2, cm_ptr)
        cargo_after = float(snap2["cargo"][ci])
        money_after = _money(snap2, int(objs2[ci, 2]))
        print("ECONOMY_ORACLE_RESULT cargo_before=%.3f cargo_after=%.3f "
              "money_before=%.0f money_after=%.0f statuses=%s"
              % (cargo, cargo_after, money_before, money_after,
                 dict(statuses)), flush=True)
        if not (cargo_after < cargo - 1e-3 or money_after > money_before):
            raise RuntimeError("Return mission did not unload cargo")
        print("ECONOMY_ORACLE_OK", flush=True)
        return 0
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
