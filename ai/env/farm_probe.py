"""Sample engine frame-rate + basic state for farm instances (pyra2yr ws).

Usage:
    python -u env/farm_probe.py 14521,14522 [--interval 10]
"""
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyra2yr.manager import Manager  # noqa: E402


async def sample(port: int, interval: float) -> None:
    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        t0 = time.time()
        s = None
        while time.time() - t0 < 30:
            s = M.state.s
            if s is not None and s.current_frame > 0:
                break
            await asyncio.sleep(0.5)
        if s is None:
            print("port %d: NO STATE" % port, flush=True)
            return
        f1, t1 = s.current_frame, time.time()
        await asyncio.sleep(interval)
        s = M.state.s
        f2, t2 = s.current_frame, time.time()
        fps = (f2 - f1) / max(t2 - t1, 1e-6)
        me = next((h for h in s.houses if h.current_player), None)
        print("port %d: frame %d->%d  fps=%.1f  houses=%d  player=%s"
              % (port, f1, f2, fps, len(s.houses), me.name if me else "?"),
              flush=True)
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:  # noqa: BLE001
            pass


async def main() -> None:
    ports = [int(p) for p in sys.argv[1].split(",")]
    interval = 10.0
    if "--interval" in sys.argv:
        interval = float(sys.argv[sys.argv.index("--interval") + 1])
    for p in ports:
        await sample(p, interval)


asyncio.run(main())
