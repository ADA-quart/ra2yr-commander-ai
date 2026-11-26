"""Scripted-opening production smoke test.

This deliberately bypasses the learned policy: every environment step is
NOOP, while the scripted opening and automatic unit-production loop run as
they do in training. It verifies barracks/refinery/war-factory completion and
that infantry/vehicle/miner production orders are accepted.

Usage:
    python -u env/_prod_smoke.py --game-dir instances/env0 --port 14521 \
        --steps 600
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")
os.environ.setdefault("RA2YRCPP_FASTLOOP", "1")

from env.actions import Action  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env0"))
    ap.add_argument("--port", type=int, default=14521)
    ap.add_argument("--steps", type=int, default=600)
    args = ap.parse_args()

    game_dir = Path(args.game_dir).resolve()
    env = RA2Env(
        port=args.port,
        game_dir=str(game_dir),
        frame_skip=10,
        poll_frequency=30,
        move_cooldown=4,
        max_steps=args.steps,
    )
    statuses: Counter[str] = Counter()
    owned_names: list[str] = []
    started = time.time()
    try:
        env.reset()
        for step in range(1, args.steps + 1):
            _, _, term, trunc, info = env.step(Action.NOOP)
            status = info.get("opening") or info.get("msg")
            if status:
                statuses[str(status)] += 1
            if step % 100 == 0:
                print(
                    "step=%d frame=%s last=%s"
                    % (step, info.get("frame"), status),
                    flush=True,
                )
            if term or trunc:
                break

        snap = env.fs.read() if env.fs is not None else None
        cmd_stats = env.fs.command_stats() if env.fs is not None else {}
        if snap is not None:
            my_hp, enemy_hp, money, buildings = env._side_value_fast(snap)
            print(
                "END frame=%s my_hp=%.0f enemy_hp=%.0f money=%.0f "
                "deployed_flag=%d"
                % (
                    int(snap["frame"]),
                    my_hp,
                    enemy_hp,
                    money,
                    int(buildings),
                ),
                flush=True,
            )
        if cmd_stats:
            print("FASTCMD", cmd_stats, flush=True)
        state = env.M.state.s if env.M is not None else None
        if state is not None:
            owned_names = env._owned_building_names(state)
            print("OWNED:", ", ".join(owned_names),
                  flush=True)
    finally:
        env.close()

    print("STATUS COUNTS", flush=True)
    for name, count in sorted(statuses.items()):
        print(f"{count}x {name}", flush=True)
    print("wall=%.1fs" % (time.time() - started), flush=True)

    checks = {
        "barracks": "Allied Barracks built+placed",
        "refinery": "Allied Ore Refinery",
        "war_factory": "Allied War Factory",
    }
    ok = True
    for label, needle in checks.items():
        present = any(needle in name for name in owned_names) or any(
            needle in name for name in statuses
        )
        print(f"CHECK {label}={present}", flush=True)
        ok = ok and present
    vehicle_ok = any(
        name.startswith("train vehicle")
        for name in statuses
    )
    miner_ok = any(
        name.startswith("train miner")
        for name in statuses
    )
    print(f"CHECK vehicle_code0={vehicle_ok}", flush=True)
    print(f"CHECK miner_code0={miner_ok}", flush=True)
    cmd_ok = bool(cmd_stats) and cmd_stats.get("executed", 0) > 0 and \
        cmd_stats.get("errors", 0) == 0
    print(f"CHECK fastcmd={cmd_ok}", flush=True)
    return 0 if ok and vehicle_ok and miner_ok and cmd_ok else 1


if __name__ == "__main__":
    sys.exit(main())
