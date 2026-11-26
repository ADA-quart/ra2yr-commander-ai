"""Smoke-rollout RA2Env on one farm instance with frame-skip pacing.

Usage:
    python -u env/farm_rollout.py [--game-dir ...] [--port 14521]
                                  [--steps 200] [--frame-skip 10]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.ra2_env import RA2Env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir",
                    default=r"C:\Projects\hsjj\ai\instances\env0")
    ap.add_argument("--port", type=int, default=14521)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--poll", type=int, default=20,
                    help="state polling rate in Hz (decision-rate cap)")
    ap.add_argument("--move-cooldown", type=int, default=4)
    args = ap.parse_args()

    env = RA2Env(port=args.port, game_dir=args.game_dir,
                 frame_skip=args.frame_skip, max_steps=10 ** 9,
                 poll_frequency=args.poll,
                 move_cooldown=args.move_cooldown)
    rng = np.random.default_rng(0)
    # Smoke policy: military/noop actions only (the scripted opening + unit
    # production run in parallel inside the env); avoids random wall spam.
    MILITARY = np.array([0, 5, 6, 7, 8, 9, 10])
    try:
        t_reset0 = time.time()
        obs, info = env.reset()
        print("reset ok in %.1fs; frame=%s; obs=%s" %
              (time.time() - t_reset0, info.get("frame"),
               {k: v.shape for k, v in obs.items()}), flush=True)
        f_prev = info.get("frame", 0)
        t0 = time.time()
        t_prev = t0
        for i in range(args.steps):
            a = int(rng.choice(MILITARY))
            obs, r, term, trunc, info = env.step(a)
            if i % 25 == 0 or i == args.steps - 1:
                now = time.time()
                dt = now - t_prev          # per-window wall time
                t_prev = now
                fr = info.get("frame", 0)
                print("step %4d frame=%d win_fps=%.0f win_steps/s=%.1f r=%.4f | %s %s %s"
                      % (i, fr, (fr - f_prev) / max(dt, 1e-6),
                         (1 if i == 0 else 25) / max(dt, 1e-6),
                         r, info.get("timing", ""), info.get("opening", ""),
                         ("placed=%s" % info["placed"]) if "placed" in info else ""),
                      flush=True)
                f_prev = fr
            if term or trunc:
                print("episode ended term=%s trunc=%s at step %d" % (term, trunc, i),
                      flush=True)
                break
        print("done", flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
