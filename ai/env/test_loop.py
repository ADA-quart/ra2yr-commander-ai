"""End-to-end smoke test of the training stack:
   start match -> encode observation -> issue a move order -> verify movement.

Usage: conda run -n ra2ai python -u env/test_loop.py
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, kill_all_games, wait_for_match_async  # noqa: E402
from env.observation import ObservationEncoder        # noqa: E402
from pyra2yr.manager import Manager                   # noqa: E402
from ra2yrproto import ra2yr                          # noqa: E402


async def run_episode(port: int) -> int:
    """Start a match and drive it through ONE pyra2yr connection."""
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()

    print("[1/3] launching game ...")
    import subprocess
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        print("[2/3] waiting for the match to begin ...")
        ok = await wait_for_match_async(timeout=90, manager=M)
        if not ok:
            print("FAIL: match did not start")
            return 1
        s = M.state.s
        print(f"      match running: frame={s.current_frame}")

        enc = ObservationEncoder()
        grid, glob = enc.encode(s)
        nz = [i for i in range(grid.shape[0]) if float(grid[i].sum()) > 0]
        print(f"[obs] frame={s.current_frame} grid={grid.shape} "
              f"non-empty channels={nz} global=[{', '.join(f'{x:.2f}' for x in glob[:6])}]")

        house = M.state.current_player()
        units = list(M.state.query_objects(h=house, a=ra2yr.ABSTRACT_TYPE_UNIT))
        print(f"[act] my mobile units: {len(units)}")
        if not units:
            print("FAIL: no units")
            return 1
        u = units[0].get()
        before = (u.coordinates.x, u.coordinates.y)
        tx, ty = before[0] + 512, before[1] + 512
        t0 = time.time()
        try:
            res = await asyncio.wait_for(
                M.M.move(objects=[u], coordinates=ra2yr.Coordinates(x=tx, y=ty, z=0)),
                timeout=10)
            print(f"[act] move -> ({tx},{ty}) code={res.result_code} in {time.time()-t0:.1f}s")
        except asyncio.TimeoutError:
            print("FAIL: command timed out")
            return 1

        for i in range(6):
            await asyncio.sleep(0.8)
            s2 = M.state.s
            if s2 is None:
                continue
            u2 = next((o for o in s2.objects if o.pointer_self == u.pointer_self), None)
            if u2 is None:
                print("[act] unit left state")
                break
            pos = (u2.coordinates.x, u2.coordinates.y)
            print(f"[act] t={i*0.8:.1f}s pos={pos}")
            if pos != before:
                print("SUCCESS: end-to-end loop works (obs -> action -> effect)")
                return 0
        print("FAIL: no movement")
        return 1
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


def main() -> int:
    import subprocess
    from pathlib import Path as _P
    print("[0/3] regenerating spawn.ini ...")
    subprocess.run([str(_P(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")),
                    r"C:\Projects\hsjj\ai\make_spawn_ini.py", "--players", "1", "--ai", "1"],
                   cwd=r"C:\Projects\hsjj\ai", capture_output=True, text=True)
    return asyncio.run(run_episode(14521))


if __name__ == "__main__":
    sys.exit(main())
