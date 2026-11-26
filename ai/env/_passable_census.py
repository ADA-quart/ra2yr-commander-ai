"""Whole-map passability census: joint (passability, quick) histogram + mask flips.

One-shot read of the live native cell table, no units and no orders.  Prints,
per ``PassabilityType`` value, how many cells the shipped ``quick == 1`` rule
accepts, how many :func:`env.faststate.passable_mask` accepts, and where the two
disagree -- the MOVE probes only covered three negative classes, so the
direction this rule *tightens* is still unmeasured.

Run explicitly with::

  C:\\Users\\Alpha\\.conda\\envs\\ra2ai\\python.exe -u env/_passable_census.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")
os.environ.setdefault("RA2YRCPP_FASTLOOP", "1")

from env.faststate import passable_mask  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def report(env) -> int:
    grid = None
    t0 = time.time()
    while time.time() - t0 < 60.0:
        grid = env.fs.read_map_grid()
        if grid is not None and int(grid.get("width", 0)) > 0:
            break
        time.sleep(0.5)
    if grid is None:
        print("CENSUS_NO_MAP_TABLE", flush=True)
        return 1

    p = np.asarray(grid["passability"], dtype=np.uint8)
    q = np.asarray(grid["quick"], dtype=np.uint8)
    known = np.asarray(grid.get("known", np.ones(p.shape, bool)), dtype=bool)
    print("CENSUS_MAP %dx%d map_seq=%s known=%.3f"
          % (int(grid["width"]), int(grid["height"]),
             grid.get("map_seq"), float(known.mean())), flush=True)

    old = (q == 1)
    new = passable_mask(grid)
    qc = np.where(q == 0xFF, 99, np.where(q == 0, 0, np.where(q == 1, 1, 2)))
    joint = Counter(zip(p.reshape(-1).tolist(), qc.reshape(-1).tolist()))
    for pv in sorted({k[0] for k in joint}):
        sel = (p == pv)
        print("CENSUS_P=%-3d q0=%d q1=%d qother=%d q255=%d | old=%d new=%d "
              "oldOnly=%d newOnly=%d"
              % (pv, joint.get((pv, 0), 0), joint.get((pv, 1), 0),
                 joint.get((pv, 2), 0), joint.get((pv, 99), 0),
                 int((old & sel).sum()), int((new & sel).sum()),
                 int((old & ~new & sel).sum()), int((~old & new & sel).sum())),
              flush=True)
    print("CENSUS_TOTAL cells=%d old=%d new=%d oldOnly=%d newOnly=%d "
          "frac_old=%.3f frac_new=%.3f"
          % (p.size, int(old.sum()), int(new.sum()),
             int((old & ~new).sum()), int((~old & new).sum()),
             float(old.mean()), float(new.mean())), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env127"))
    ap.add_argument("--port", type=int, default=14648)
    args = ap.parse_args()

    env = RA2Env(port=args.port, game_dir=str(Path(args.game_dir).resolve()),
                 frame_skip=10, poll_frequency=30, move_cooldown=4,
                 max_steps=10 ** 6)
    code = 1
    try:
        env.reset()
        code = report(env)
    finally:
        env.close()
        print("CENSUS_CLEANUP rc=%d" % code, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
