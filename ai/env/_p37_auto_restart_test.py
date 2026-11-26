"""Manual P3.6-auto soak: real losses, no file-sentinel race.

This starts a hidden env127 match only when this script is run explicitly.
It uses env127's current strong-AI test configuration and counts successful
in-place automatic restarts after real losses.

Run from C:\\Projects\\hsjj\\ai:
    python env\\_p37_auto_restart_test.py --losses 20
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")

from env.actions import Action  # noqa: E402
from env.game_manager import GameManager  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
PORT = 14648
DRY_HEAT = Path(r"C:\Users\Alpha\.conda\envs\ra2ai\Lib\site-packages"
                r"\pyra2yr\data\dry_heat.map")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--losses", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=3000)
    args = ap.parse_args()

    gm = GameManager(game_dir=INST, ws_port=PORT)
    gm.stop_game()
    map_ini = INST / "spawnmap.ini"
    map_bak = INST / "spawnmap.p37test.bak"
    if map_bak.exists():
        map_bak.unlink()
    shutil.copy2(map_ini, map_bak)
    if DRY_HEAT.exists():
        shutil.copy2(DRY_HEAT, map_ini)
        print("test map: dry_heat", flush=True)
    else:
        print("test map: current (dry_heat unavailable)", flush=True)
    env = RA2Env(
        port=PORT,
        game_dir=str(INST),
        frame_skip=10,
        poll_frequency=2,
        max_steps=args.max_steps,
        inplace_restart=True,
    )
    losses = 0
    timeouts = 0
    fallbacks = 0
    recycles = 0
    max_restart_s = 0.0
    try:
        env.reset()
        # This is a terminal/restart soak, not a policy test.  Keep the
        # player passive so the strong-AI test match reaches defeat quickly
        # and repeatedly; the scripted base-building path would otherwise
        # make a single episode last many minutes.
        env.opening_done = True
        print("match started", flush=True)
        while losses < args.losses:
            print("waiting for loss %d/%d ..." % (losses + 1, args.losses),
                  flush=True)
            while True:
                _, _, terminated, truncated, info = env.step(int(Action.NOOP))
                if terminated or truncated:
                    outcome = info.get("outcome")
                    if outcome == "timeout" and truncated:
                        timeouts += 1
                        print("TIMEOUT episode (restart path) total=%d"
                              % timeouts, flush=True)
                        break
                    if outcome != "loss":
                        raise RuntimeError(
                            "expected loss, got %r at frame %s"
                            % (outcome, info.get("frame")))
                    if not env._auto_restart_pending:
                        raise RuntimeError(
                            "loss was not accompanied by a DLL terminal event")
                    break
            t0 = time.time()
            try:
                env.reset_inplace()
            except Exception as e:  # noqa: BLE001
                fallbacks += 1
                print("RESTART FAILED: %s: %s" % (type(e).__name__, e),
                      flush=True)
                raise
            # reset_inplace() re-enables the scripted opening; this soak must
            # stay passive after every restart so each episode reaches a
            # real defeat instead of the harness building a base again.
            env.opening_done = True
            dt = time.time() - t0
            is_loss = (info.get("outcome") == "loss")
            max_restart_s = max(max_restart_s, dt)
            kind = getattr(env, "last_restart_kind", "?")
            if kind == "process":
                recycles += 1
            if is_loss:
                losses += 1
            meta = env.fs.meta() if env.fs is not None else None
            print(
                "%s %d/%d kind=%s restart=%.1fs terminal=%s restart=%s "
                "pending=%s frame=%s"
                % ("LOSS" if is_loss else "TIMEOUT-RESET",
                   losses if is_loss else timeouts, args.losses, kind, dt,
                   meta.get("terminal_seq") if meta else None,
                   meta.get("restart_seq") if meta else None,
                   meta.get("restart_pending") if meta else None,
                   meta.get("frame") if meta else None),
                flush=True,
            )
        print(
            "SOAK PASS losses=%d timeouts=%d fallbacks=%d recycles=%d "
            "max_restart=%.1fs"
            % (losses, timeouts, fallbacks, recycles, max_restart_s),
            flush=True,
        )
        return 0
    finally:
        env.close()
        gm.stop_game()
        if map_bak.exists():
            shutil.copy2(map_bak, map_ini)
            map_bak.unlink()
        print("spawnmap.ini restored", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
