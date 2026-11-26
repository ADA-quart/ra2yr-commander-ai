"""Quick poll of the game state: prints frame/stage/objects a few times so we
can see whether the main loop is actually advancing (also works when the game
window is in the background).

Usage: conda run -n ra2ai python quick_state.py [port] [samples]
"""
import asyncio
import sys

from pyra2yr.manager import Manager


async def main(port: int, samples: int) -> int:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    frames = []
    try:
        for i in range(samples):
            await asyncio.sleep(1.2)
            s = M.state.s
            if s is None:
                print(f"  [{i}] no state yet")
                continue
            frames.append(s.current_frame)
            print(f"  [{i}] frame={s.current_frame} stage={s.stage} "
                  f"objects={len(s.objects)} houses={len(s.houses)}")
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass
    if len(frames) >= 2 and frames[-1] > frames[0]:
        print(f"OK: main loop is advancing ({frames[0]} -> {frames[-1]})")
        return 0
    print(f"STALLED or not in game: frames={frames}")
    return 1


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    sys.exit(asyncio.run(main(p, n)))
