"""Base-building bot: deploy MCV -> follow the standard build order -> attack.

This is the "algorithm AI" stage: it uses pyra2yr's ExManager helpers
(deploy_mcv / produce_and_place / begin_production) which wrap
ProduceOrder + PlaceQuery + PlaceBuilding.

Build order taken from the CnCNet forum guide:
    power -> barracks -> refinery -> war factory -> (more refineries / war
    factories) -> radar -> battle lab

Usage: conda run -n ra2ai python -u env/build_bot.py [minutes]
"""
import asyncio
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.test_util import ExManager                          # noqa: E402
from pyra2yr.util import coord2array                             # noqa: E402
from ra2yrproto import ra2yr                                     # noqa: E402

# Standard YR allied opening (CnCNet forum guide): power first (nothing can be
# built without electricity headroom), then eco, then military production.
# Each entry: (label, regex matched against the game's TypeClass names)
BUILD_ORDER = [
    ("power",       r"Allied\s+Power\s+Plant"),
    ("refinery",    r"Allied\s+Ore\s+Refinery"),
    ("barracks",    r"Allied\s+Barracks"),
    ("power#2",     r"Allied\s+Power\s+Plant"),
    ("war_factory", r"Allied\s+War\s+Factory"),
    ("radar",       r"Airforce\s+Command"),
]


def find_type(state, pattern: str):
    """Resolve a TypeClass by name pattern (BuildableTypes.get() is unreliable
    on this Ares/Phobos build)."""
    import re
    rx = re.compile(pattern, re.I)
    for t in state.query_type_class(p=".+"):
        if rx.search(t.name):
            return t
    return None


async def build_bot(port: int, minutes: float) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()

    print("[1/3] spawn.ini: 1 player + 1 in-game AI ...")
    subprocess.run([str(Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")),
                    r"C:\Projects\hsjj\ai\make_spawn_ini.py",
                    "--players", "1", "--ai", "1", "--units", "6"],
                   cwd=r"C:\Projects\hsjj\ai", capture_output=True, text=True)

    print("[2/3] launching game ...")
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = ExManager(address="127.0.0.1", port=port, poll_frequency=10)
    M.start()
    built = []
    try:
        print("[3/3] waiting for the match ...")
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: match did not start")
            return 1
        await asyncio.sleep(4)     # let the game settle

        # --- 1. deploy the MCV -------------------------------------------
        try:
            await asyncio.wait_for(M.deploy_mcv(), timeout=60)
            print("[AI] base deployed (MCV -> Construction Yard)")
        except Exception as e:
            print("[AI] deploy_mcv failed:", type(e).__name__, e)
            return 1

        # --- 2. follow the build order -----------------------------------
        for key, pattern in BUILD_ORDER:
            t = find_type(M.state, pattern)
            if t is None:
                print(f"[AI] cannot resolve buildable '{key}' ({pattern})")
                continue
            try:
                cy_type = find_type(M.state, r"Construction\s+Yard")
                cy = next(M.state.query_objects(t=cy_type,
                                                h=M.state.current_player()))
                # produce_and_place expects a numpy [x, y, z] array, NOT the
                # protobuf Coordinates object (it calls coords.size internally)
                coords = coord2array(cy.get().coordinates)
            except Exception as e:
                print("[AI] no construction yard:", type(e).__name__)
                break
            try:
                await asyncio.wait_for(M.produce_and_place(t, coords), timeout=180)
                built.append(key)
                print(f"[AI] built {key} ({len(built)}/{len(BUILD_ORDER)})")
            except asyncio.TimeoutError:
                print(f"[AI] {key}: timeout")
            except Exception as e:
                print(f"[AI] {key} failed: {type(e).__name__} {e}")

        print(f"[AI] construction phase done: {built}")

        # --- 3. keep attacking with whatever we have ---------------------
        deadline = time.time() + minutes * 60
        while time.time() < deadline:
            s = M.state.s
            if s is None or s.current_frame == 0:
                print("[AI] match ended")
                break
            me = next((h for h in s.houses if h.current_player), None)
            if me is None or me.defeated:
                print("[AI] defeated")
                break
            mine = [o for o in s.objects
                    if o.on_map and o.pointer_house == me.self and not o.deployed]
            units = [o for o in mine if o.health < 900]
            real = {h.self for h in s.houses
                    if h.name not in ("Neutral", "Special") and not h.defeated}
            enemies = [o for o in s.objects
                       if o.on_map and o.pointer_house in real
                       and o.pointer_house != me.self]
            if units and enemies:
                target = enemies[0]
                try:
                    await asyncio.wait_for(
                        M.M.attack_move(objects=units, coordinates=target.coordinates),
                        timeout=5)
                    print(f"[AI] {len(units)} units -> enemy at "
                          f"({target.coordinates.x},{target.coordinates.y})")
                except Exception as e:
                    print("[AI] attack order failed:", type(e).__name__)
            await asyncio.sleep(3)

        print("=== build bot finished ===")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    mins = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    sys.exit(asyncio.run(build_bot(14521, mins)))
