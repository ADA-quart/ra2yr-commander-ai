"""Verify the AI->game direction: issue a move order and watch the unit move.

Usage: conda run -n ra2ai python test_order.py [port]
"""
import asyncio
import sys

from pyra2yr.manager import Manager
from ra2yrproto import ra2yr


async def main(port: int) -> int:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 10
    M.start()
    try:
        for _ in range(20):
            await asyncio.sleep(0.5)
            if M.state.s is not None and M.state.s.current_frame > 0:
                break
        s = M.state.s
        if s is None:
            print("FAIL: no state")
            return 1
        me = next((h for h in s.houses if h.current_player), None)
        if me is None:
            print("FAIL: no current player house")
            return 1
        print(f"player house: array_index={me.array_index} name={me.name!r} "
              f"self=0x{me.self:X} money={me.money}")

        mine = [o for o in s.objects if o.pointer_house == me.self]
        print(f"my objects: {len(mine)}")

        # ask the state manager for real mobile units of my house
        house = M.state.current_player()
        units = list(M.state.query_objects(h=house, a=ra2yr.ABSTRACT_TYPE_UNIT))
        print(f"mobile units (ABSTRACT_TYPE_UNIT): {len(units)}")
        if not units:
            units = list(M.state.query_objects(h=house, a=ra2yr.ABSTRACT_TYPE_INFANTRY))
            print(f"  infantry fallback: {len(units)}")
        if not units:
            print("FAIL: no mobile units found")
            return 1

        entry = units[0]
        u = entry.get()
        before = (u.coordinates.x, u.coordinates.y)
        print(f"picked unit pointer=0x{u.pointer_self:X} pos={before} hp={u.health} "
              f"mission={u.current_mission}")

        tx, ty = before[0] + 1536, before[1] + 512
        print(f"-> move order to ({tx},{ty})")
        try:
            res = await asyncio.wait_for(
                M.M.move(objects=[u], coordinates=ra2yr.Coordinates(x=tx, y=ty, z=0)),
                timeout=10.0)
            print("   command result code:", res.result_code, "err:", res.error_message)
        except asyncio.TimeoutError:
            print("   command TIMED OUT (game main loop did not consume it)")
            return 1

        for i in range(8):
            await asyncio.sleep(1.0)
            s2 = M.state.s
            if s2 is None:
                continue
            u2 = next((o for o in s2.objects if o.pointer_self == u.pointer_self), None)
            if u2 is None:
                print("   unit no longer in state")
                break
            pos = (u2.coordinates.x, u2.coordinates.y)
            print(f"   t={i+1}s pos={pos} mission={u2.current_mission}")
            if pos != before:
                print("SUCCESS: unit moved -> AI can command the game")
                return 0
        print("FAIL: no movement observed")
        return 1
    finally:
        await M.stop()


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
