"""Attach an external bot to the CURRENTLY RUNNING match (no relaunch).

Deploys the local player's MCV (if packed), then sends mobile units to attack
the nearest known enemy each cycle (scouts toward the map centre otherwise).
Used together with the ai_bridge stack so BOTH sides of a smoke match are alive:
  * AI house  -> built-in AI economy + our file bridge + ai_brain tactics
  * player_0  -> this script (pyra2yr websocket)

Usage:
    conda run -n ra2ai python -u env/attach_player_bot.py [minutes] [port]
"""
import asyncio
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyra2yr.manager import Manager            # noqa: E402
from ra2yrproto import ra2yr                   # noqa: E402


def dist(a, b) -> float:
    return math.hypot(a.coordinates.x - b.coordinates.x,
                      a.coordinates.y - b.coordinates.y)


async def run(port: int, minutes: float) -> int:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        t0 = time.time()
        deployed = False
        print("=== attach bot running (watch the game window) ===", flush=True)
        while time.time() < t0 + minutes * 60:
            s = M.state.s
            if s is None or s.current_frame == 0:
                print("match finished / not running", flush=True)
                await asyncio.sleep(1)
                continue
            me = next((h for h in s.houses if h.current_player), None)
            if me is None or me.defeated:
                print("defeated / match over", flush=True)
                break

            mine = [o for o in s.objects if o.on_map and o.pointer_house == me.self]
            mcv = next((o for o in mine if not o.deployed and o.health >= 900), None)
            units = [o for o in mine if not o.deployed and o.health < 900]

            if not deployed and mcv is not None:
                try:
                    await asyncio.wait_for(M.M.deploy(mcv), timeout=5)
                    deployed = True
                    print(f"[P] deployed MCV at ({mcv.coordinates.x},{mcv.coordinates.y})",
                          flush=True)
                except Exception as e:  # noqa: BLE001
                    print("[P] deploy failed:", type(e).__name__, e, flush=True)
                await asyncio.sleep(3)
            elif not deployed and mcv is None and any(o.deployed for o in mine):
                deployed = True

            real = {h.self for h in s.houses
                    if not h.defeated and h.name not in ("Neutral", "Special")}
            enemies = [o for o in s.objects
                       if o.on_map and o.pointer_house in real and o.pointer_house != me.self]

            if units:
                if enemies:
                    anchor = units[0]
                    target = min(enemies, key=lambda e: dist(anchor, e))
                    try:
                        await asyncio.wait_for(
                            M.M.attack_move(objects=units,
                                            coordinates=target.coordinates), timeout=5)
                        print(f"[P] {len(units)} units -> attack "
                              f"({target.coordinates.x},{target.coordinates.y})", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("[P] order failed:", type(e).__name__, flush=True)
                else:
                    tx = 16000 + (int(time.time()) % 3) * 2000
                    try:
                        await asyncio.wait_for(
                            M.M.attack_move(
                                objects=units,
                                coordinates=ra2yr.Coordinates(x=tx, y=40000, z=0)),
                            timeout=5)
                        print(f"[P] no enemy visible -> {len(units)} units scout to ({tx},40000)",
                              flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("[P] scout failed:", type(e).__name__, flush=True)
            else:
                print(f"[P] no mobile units (frame={s.current_frame})", flush=True)

            await asyncio.sleep(2.0)

        print("=== attach bot finished ===", flush=True)
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    mins = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 14521
    sys.exit(asyncio.run(run(port, mins)))
