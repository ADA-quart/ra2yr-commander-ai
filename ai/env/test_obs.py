"""Smoke test for the observation encoder against the running game."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyra2yr.manager import Manager            # noqa: E402
from env.observation import ObservationEncoder  # noqa: E402


async def main(port: int) -> int:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        for _ in range(30):
            await asyncio.sleep(0.5)
            if M.state.s is not None and M.state.s.current_frame > 0:
                break
        s = M.state.s
        if s is None:
            print("no state")
            return 1
        enc = ObservationEncoder()
        grid, glob = enc.encode(s)
        print(f"frame={s.current_frame} objects={len(s.objects)} houses={len(s.houses)}")
        print(f"grid={grid.shape} dtype={grid.dtype} checksum={grid.sum():.2f}")
        nz = [i for i in range(grid.shape[0]) if float(grid[i].sum()) > 0]
        print(f"non-empty channels: {nz}")
        print("global:", [round(float(x), 3) for x in glob])
        if not nz:
            print("WARN: no objects painted into the grid")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
