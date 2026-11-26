"""Demo bot: a rule-based agent that visibly plays the game, so you can watch
the AI command units in a real match.

Behaviour loop (every ~2s):
  1. deploy the MCV if it is still packed
  2. send every mobile unit to attack the nearest known enemy
  3. if no enemy is visible, push toward the map centre (scouting)

Usage:
    conda run -n ra2ai python -u env/demo_bot.py [minutes]
"""
import asyncio
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.manager import Manager                            # noqa: E402
from ra2yrproto import ra2yr                                    # noqa: E402


def dist(a, b) -> float:
    return math.hypot(a.coordinates.x - b.coordinates.x,
                      a.coordinates.y - b.coordinates.y)


async def demo(port: int, minutes: float) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()

    print("[1/3] generating spawn.ini (1 player + 1 in-game AI + 8 units) ...")
    subprocess.run([str(Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")),
                    r"C:\Projects\hsjj\ai\make_spawn_ini.py",
                    "--players", "1", "--ai", "1", "--units", "8"],
                   cwd=r"C:\Projects\hsjj\ai", capture_output=True, text=True)

    print("[2/3] launching the game ...")
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        print("[3/3] waiting for the match ...")
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: match did not start")
            return 1

        t0 = time.time()
        deadline = t0 + minutes * 60
        deployed = False
        print("=== AI is now playing (watch the game window) ===")
        while time.time() < deadline:
            s = M.state.s
            if s is None or s.current_frame == 0:
                print("match ended")
                break
            me = next((h for h in s.houses if h.current_player), None)
            if me is None or me.defeated:
                print("defeated / match over")
                break

            # Raw objects of my house. Buildings report deployed=True (and are
            # skipped); the MCV is the only tall-HP packed object we must deploy.
            mine = [o for o in s.objects if o.on_map and o.pointer_house == me.self]
            mcv = next((o for o in mine
                        if not o.deployed and o.health >= 900), None)
            my_units = [o for o in mine if not o.deployed and o.health < 900]

            # 1) deploy MCV
            if not deployed and mcv is not None:
                try:
                    await asyncio.wait_for(M.M.deploy(mcv), timeout=5)
                    deployed = True
                    print(f"[AI] deployed MCV at "
                          f"({mcv.coordinates.x},{mcv.coordinates.y}) -> base building")
                except Exception as e:
                    print("[AI] deploy failed:", type(e).__name__, e)
                await asyncio.sleep(3)
            elif not deployed and mcv is None and any(o.deployed for o in mine):
                deployed = True      # already unpacked

            # 2) enemies (other houses, not neutral/special)
            enemies = [o for o in s.objects
                       if o.on_map and o.pointer_house not in (0,)
                       and o.pointer_house != me.self]
            # filter out neutral/special houses by pointer set of real houses
            real = {h.self for h in s.houses if not h.defeated
                    and h.name not in ("Neutral", "Special")}
            enemies = [o for o in enemies if o.pointer_house in real]

            if my_units:
                if enemies:
                    anchor = my_units[0]
                    target = min(enemies, key=lambda e: dist(anchor, e))
                    try:
                        await asyncio.wait_for(
                            M.M.attack_move(objects=my_units, coordinates=target.coordinates),
                            timeout=5)
                        print(f"[AI] {len(my_units)} units -> attack enemy at "
                              f"({target.coordinates.x},{target.coordinates.y})")
                    except Exception as e:
                        print("[AI] order failed:", type(e).__name__)
                else:
                    tx = 16000 + (int(time.time()) % 3) * 2000
                    ty = 40000
                    try:
                        await asyncio.wait_for(
                            M.M.attack_move(objects=my_units,
                                            coordinates=ra2yr.Coordinates(x=tx, y=ty, z=0)),
                            timeout=5)
                        print(f"[AI] no enemy visible -> {len(my_units)} units scout to ({tx},{ty})")
                    except Exception as e:
                        print("[AI] scout order failed:", type(e).__name__)
            else:
                print(f"[AI] no mobile units (frame={s.current_frame})")

            await asyncio.sleep(2.0)

        print("=== demo finished ===")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    mins = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    sys.exit(asyncio.run(demo(14521, mins)))
