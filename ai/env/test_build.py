"""Probe which buildings the game actually lets us start producing.

Deploys the MCV, then tries PRODUCE_ACTION_BEGIN on every candidate from the
standard build order and reports the game's own verdict for each.
"""
import asyncio
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.test_util import ExManager                          # noqa: E402
from ra2yrproto import ra2yr                                     # noqa: E402

CANDIDATES = [
    r"Allied\s+Power\s+Plant",
    r"Allied\s+Barracks",
    r"Allied\s+Ore\s+Refinery",
    r"Allied\s+War\s+Factory",
    r"Airforce\s+Command",
    r"Soviet\s+Tesla\s+Reactor",
    r"Soviet\s+Barracks",
]


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    subprocess.run([str(Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")),
                    r"C:\Projects\hsjj\ai\make_spawn_ini.py",
                    "--players", "1", "--ai", "1", "--units", "4"],
                   cwd=r"C:\Projects\hsjj\ai", capture_output=True, text=True)
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = ExManager(address="127.0.0.1", port=port, poll_frequency=10)
    M.start()
    try:
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: no match")
            return 1
        await asyncio.sleep(3)
        print(f"faction = {M.state.current_player().faction!r}")

        # deploy MCV first: you cannot build anything without a con-yard
        try:
            await asyncio.wait_for(M.deploy_mcv(), timeout=60)
            print("MCV deployed -> Construction Yard\n")
        except Exception as e:
            print("deploy failed:", type(e).__name__, e)
            return 1

        await asyncio.sleep(2)
        by_name = {}
        for t in M.state.query_type_class(p=".+"):
            by_name.setdefault(t.name, t)

        for pat in CANDIDATES:
            import re
            rx = re.compile(pat, re.I)
            matches = [t for n, t in by_name.items() if rx.search(n)]
            if not matches:
                print(f"{pat:<30} -> type not found")
                continue
            t = matches[0]
            try:
                res = await asyncio.wait_for(
                    M.M.start_production(t), timeout=10)
                code = getattr(res, "result_code", "?")
                print(f"{t.name:<30} -> OK (code={code}, cost={t.cost})")
                # cancel it so the next probe has a free factory
                try:
                    await asyncio.wait_for(
                        M.M.produce_order(object_type=t,
                                          action=ra2yr.PRODUCE_ACTION_CANCEL),
                        timeout=5)
                except Exception:
                    pass
                await asyncio.sleep(1.5)
            except asyncio.TimeoutError:
                print(f"{t.name:<30} -> TIMEOUT")
            except Exception as e:
                msg = str(e).split("{")[0].strip()
                print(f"{t.name:<30} -> REJECTED: {msg[:80]}")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
