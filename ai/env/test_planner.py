"""Show what the dependency-aware planner produces for a few goals."""
import asyncio
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.build_planner import plan_for, find_building   # noqa: E402
from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.manager import Manager                     # noqa: E402


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    M = Manager(address="127.0.0.1", port=port, poll_frequency=5)
    M.start()
    try:
        if not await wait_for_match_async(timeout=120, manager=M):
            print("FAIL: no match")
            return 1
        sm = M.state
        goals = [
            ["Battle Lab"],
            ["Patriot Missile"],
            ["Prism Cannon"],
            ["Battle Lab", "Patriot Missile", "Service Depot"],
        ]
        for g in goals:
            plan = plan_for(sm, g, owned=["Allied Construction Yard"],
                            faction_prefix="Allied")
            print(f"\nGOAL {g}:")
            for i, name in enumerate(plan, 1):
                print(f"   {i}. {name}")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
