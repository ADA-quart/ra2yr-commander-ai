import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import GameManager
from pyra2yr.manager import Manager


async def watch(port, dur=120):
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    t0 = time.time()
    last = None
    while time.time() - t0 < dur:
        s = M.state.s
        if s is not None:
            me = next((h for h in s.houses if h.current_player), None)
            n = sum(1 for o in s.objects
                    if me is not None and o.pointer_house == me.self)
            cur = (s.current_frame, s.stage, (me.defeated if me else None), n)
            if cur != last:
                print("%6.1fs frame=%-6s stage=%s defeated=%s my_objs=%s"
                      % (time.time() - t0, cur[0], cur[1], cur[2], cur[3]),
                      flush=True)
                last = cur
        await asyncio.sleep(0.4)


def main():
    gm = GameManager(game_dir=Path(r"C:\Projects\hsjj\ai\instances\env0"),
                     ws_port=14521)
    gm.stop_game()
    gm.ensure_tunnel()
    ok = gm.start_game(wait=False)
    print("start_game:", ok, flush=True)
    asyncio.run(watch(14521, 120))


main()
