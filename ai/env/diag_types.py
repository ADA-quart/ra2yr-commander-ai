"""Diagnose why unit queries come back empty: dump raw objects and abstract-type counts."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402
from ra2yrproto import ra2yr          # noqa: E402


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    print("launching a fresh match ...")
    import subprocess
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: match did not start")
            return 1
        s = M.state.s
        me = next((h for h in s.houses if h.current_player), None)
        if me is None:
            print("no current player")
            return 1
        print(f"frame={s.current_frame} objects={len(s.objects)}")
        print(f"me: money={me.money} defeated={me.defeated} self=0x{me.self:X}")

        mine = [o for o in s.objects if o.pointer_house == me.self]
        print(f"objects with pointer_house==me.self: {len(mine)}")
        for o in mine[:12]:
            print(f"  idx={o.array_index} hp={o.health} mission={o.current_mission} "
                  f"deployed={o.deployed} on_map={o.on_map} "
                  f"pos=({o.coordinates.x},{o.coordinates.y}) "
                  f"ttype=0x{o.pointer_technotypeclass:X}")

        # how many distinct house pointers are there?
        ptrs = {}
        for o in s.objects:
            ptrs[o.pointer_house] = ptrs.get(o.pointer_house, 0) + 1
        print("objects per house pointer:", {hex(k): v for k, v in list(ptrs.items())[:8]})

        # abstract type query counts
        for name in ["ABSTRACT_TYPE_UNIT", "ABSTRACT_TYPE_INFANTRY", "ABSTRACT_TYPE_VEHICLE",
                     "ABSTRACT_TYPE_AIRCRAFT", "ABSTRACT_TYPE_BUILDING",
                     "ABSTRACT_TYPE_BUILDINGTYPE", "ABSTRACT_TYPE_TECHNO"]:
            a = getattr(ra2yr, name, None)
            if a is None:
                continue
            try:
                n = len(list(M.state.query_objects(a=a)))
            except Exception as e:
                n = f"err {type(e).__name__}"
            print(f"  {name}: {n}")

        # house-filtered queries (this is what demo_bot used)
        house = M.state.current_player()
        print(f"\ncurrent_player() -> self=0x{house.self:X}")
        try:
            by_house = list(M.state.query_objects(h=house, a=ra2yr.ABSTRACT_TYPE_UNIT))
            print(f"  query_objects(h=current_player, a=UNIT): {len(by_house)}")
        except Exception as e:
            print("  query_objects(h=..., a=UNIT) failed:", type(e).__name__, e)
        try:
            by_house2 = [o for o in M.state.query_objects(a=ra2yr.ABSTRACT_TYPE_UNIT)
                         if o.o.pointer_house == house.self]
            print(f"  manual filter by pointer_house: {len(by_house2)}")
        except Exception as e:
            print("  manual filter failed:", type(e).__name__, e)
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
