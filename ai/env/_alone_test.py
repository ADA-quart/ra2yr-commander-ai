import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import GameManager
from pyra2yr.manager import Manager


async def probe(port, wait=90):
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        s = None
        t0 = time.time()
        while time.time() - t0 < wait:
            s = M.state.s
            if s is not None and s.current_frame > 0:
                break
            await asyncio.sleep(0.5)
        if s is None or s.current_frame == 0:
            return "NO STATE"
        f1 = s.current_frame
        await asyncio.sleep(8)
        s2 = M.state.s
        fps = (s2.current_frame - f1) / 8.0
        me = next((h for h in s2.houses if h.current_player), None)
        n = sum(1 for o in s2.objects
                if me is not None and o.pointer_house == me.self)
        return dict(frame=s2.current_frame, fps=round(fps),
                    defeated=(me.defeated if me else None), my_objects=n)
    finally:
        await M.stop()


def main():
    gm = GameManager(game_dir=Path(r"C:\Projects\hsjj\ai\instances\env0"),
                     ws_port=14521)
    gm.stop_game()
    ok = gm.start_game(wait=True, timeout=150)
    print("game started:", ok, flush=True)
    time.sleep(5)
    print("probe:", asyncio.run(probe(14521)), flush=True)


main()
