"""pyra2yr connectivity check against a running ra2yrcpp-enabled gamemd.exe.

Usage:
    conda run -n ra2ai python pyra2yr_check.py [port]
"""
import asyncio
import sys

from pyra2yr.manager import Manager


def safe(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


async def main(port: int) -> int:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 10
    M.start()
    try:
        # wait for first state
        for _ in range(30):
            await asyncio.sleep(0.5)
            s = M.state.s
            if s is not None and getattr(s, "current_frame", 0) > 0:
                break
        s = M.state.s
        if s is None:
            print("FAIL: no state received")
            return 1
        print("OK: connected")
        print("  current_frame =", s.current_frame)
        print("  stage         =", s.stage)
        print("  crc           =", getattr(s, "crc", "n/a"))
        print("  houses        =", len(s.houses))
        for h in list(s.houses)[:6]:
            print(f"    house[{h.array_index}] name={safe(h.name)!r} faction={safe(h.faction)!r} "
                  f"money={h.money} power={h.power_output}/{h.power_drain} "
                  f"current={h.current_player} human={h.is_human_player} defeated={h.defeated}")
        objs = list(s.objects)
        print("  objects       =", len(objs))
        for o in objs[:8]:
            print(f"    obj[{o.array_index}] hp={o.health} "
                  f"pos=({o.coordinates.x},{o.coordinates.y}) "
                  f"mission={o.current_mission} on_map={o.on_map}")
        return 0
    finally:
        await M.stop()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(port)))
