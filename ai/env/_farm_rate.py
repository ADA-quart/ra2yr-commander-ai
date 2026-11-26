import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, r"C:\Projects\hsjj\ai")
from pyra2yr.manager import Manager

async def probe(port):
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        t0 = time.time()
        s = None
        while time.time() - t0 < 25:
            s = M.state.s
            if s is not None and s.current_frame > 0:
                break
            await asyncio.sleep(0.5)
        if s is None or s.current_frame == 0:
            print("port %d: NO STATE" % port, flush=True)
            return
        f1 = s.current_frame
        await asyncio.sleep(6)
        s2 = M.state.s
        fps = (s2.current_frame - f1) / 6.0
        me = next((h for h in s2.houses if h.current_player), None)
        n_obj = sum(1 for o in s2.objects if me is not None and o.pointer_house == me.self)
        print("port %d: frame=%d fps=%.0f defeated=%s my_objects=%d"
              % (port, s2.current_frame, fps,
                 me.defeated if me else "?", n_obj), flush=True)
    finally:
        await M.stop()

async def main():
    for p in range(14521, 14537):
        await probe(p)

asyncio.run(main())
