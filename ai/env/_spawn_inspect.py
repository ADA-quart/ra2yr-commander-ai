"""One-shot env127 object inventory for the startup scenario."""
from __future__ import annotations

import os
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

from env.actions import Action  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def main() -> int:
    env = RA2Env(
        port=14648,
        game_dir=str(AI / "instances" / "env127"),
        frame_skip=10,
        poll_frequency=30,
        max_steps=20,
    )
    try:
        env.reset()
        for _ in range(3):
            env.step(Action.NOOP)
        state = env.M.state.s
        types = {int(t.pointer_self): str(t.name)
                 for t in env.M.state.query_type_class(p=".+")}
        me = next((h for h in state.houses if h.current_player), None)
        rows = []
        for o in state.objects:
            if o.pointer_house != me.self:
                continue
            rows.append((types.get(int(o.pointer_technotypeclass), "?"),
                         int(o.health), bool(o.on_map), bool(o.deployed),
                         bool(o.in_limbo),
                         int(o.coordinates.x), int(o.coordinates.y)))
        rows.sort()
        print("SPAWN_OBJECTS", len(rows), flush=True)
        for name, hp, on_map, deployed, limbo, x, y in rows[:100]:
            print("OBJ name=%s hp=%d on_map=%s deployed=%s limbo=%s x=%d y=%d"
                  % (name, hp, on_map, deployed, limbo, x, y), flush=True)
        print("HAS_CMIN", any("Chrono Miner" in r[0] or
                              "War Miner" in r[0] for r in rows), flush=True)
        print("HAS_REFINERY", any("Ore Refinery" in r[0] for r in rows),
              flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
