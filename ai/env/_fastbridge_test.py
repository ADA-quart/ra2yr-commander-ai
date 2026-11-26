"""Phase-1 verification: DLL snapshot vs WS proto state (env127)."""
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"C:\Projects\hsjj\ai")
os.environ["RA2YRCPP_FASTBRIDGE"] = "1"
from env.faststate import FastState  # noqa: E402
from env.observation import ObservationEncoder, encode_fast  # noqa: E402
from env.game_manager import (GameManager,  # noqa: E402
                              hidden_desktop_startupinfo,
                              wait_for_match_async)
from pyra2yr.manager import Manager  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
PORT = 14648

gm = GameManager(game_dir=INST, ws_port=PORT)
gm.stop_game()
gm.ensure_tunnel()
time.sleep(2)
proc = subprocess.Popen(
    [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
    cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("spawned pid", proc.pid, flush=True)


async def main():
    M = Manager(address="127.0.0.1", port=PORT)
    M.poll_frequency = 5
    M.start()
    try:
        ok = await wait_for_match_async(timeout=300, ws_port=PORT, manager=M)
        print("match started:", ok, flush=True)
        if not ok:
            return 1
        fs = FastState(PORT)
        assert fs.open(30), "shared memory open failed"
        enc = ObservationEncoder()
        for i in range(8):
            snap = fs.read()
            s = M.state.s
            if snap is None or s is None:
                print("t=%d snap/state missing" % i, flush=True)
            else:
                nh = len(snap["houses"])
                no = len(snap["objects"])
                print("t=%d seq=%d frame=%s/%s houses=%d/%d objects=%d/%d "
                      "factions=%s"
                      % (i, snap["seq"], snap["frame"], s.current_frame,
                         nh, len(s.houses), no, len(s.objects),
                         ",".join(snap["factions"])[:40]), flush=True)
                g1, gg1 = enc.encode(s)
                g2, gg2 = encode_fast(snap, enc.map_cells)
                print("    obs: grid_maxdiff=%.3f glob_maxdiff=%.3f"
                      % (float(np.abs(g1 - g2).max()),
                         float(np.abs(gg1[10:] - gg2[10:]).max())),
                      flush=True)
            await asyncio.sleep(2)
        fs.close()
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=3)
        except Exception:
            pass


code = 1
try:
    code = asyncio.run(main())
except Exception as e:  # noqa: BLE001
    print("MAIN ERROR:", type(e).__name__, e, flush=True)
finally:
    gm.stop_game()
print("DONE code=%d" % code, flush=True)
sys.exit(code)
