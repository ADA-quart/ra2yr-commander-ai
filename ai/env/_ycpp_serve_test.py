"""P2 test: external-sentinel in-process restart (serve mode), env127.

Flow:
  1. launch env127 hidden with RA2YRCPP_POC_SAVELOAD=serve
  2. one Manager for the whole session
  3. phase A: 3 plain restarts -- write restart_req -> wait restart_done ->
     wait for the new match to stream again; print timings
  4. phase B: hot-swap spawnmap.ini to dry_heat.map, one more restart,
     print the dll's [mapdata] bounds before/after, then restore the map
"""
import asyncio
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")
os.environ["RA2YRCPP_POC_SAVELOAD"] = "serve"
from env.game_manager import (GameManager,  # noqa: E402
                              hidden_desktop_startupinfo,
                              wait_for_match_async)
from pyra2yr.manager import Manager  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
DRY_HEAT = Path(r"C:\Users\Alpha\.conda\envs\ra2ai\Lib\site-packages"
                r"\pyra2yr\data\dry_heat.map")
REQ = INST / "restart_req"
REQ_TMP = INST / "restart_req.tmp"
DONE = INST / "restart_done"

gm = GameManager(game_dir=INST, ws_port=14648)
gm.stop_game()
for f in (REQ, REQ_TMP, DONE):
    if f.exists():
        f.unlink()
gm.ensure_tunnel()
time.sleep(2)

proc = subprocess.Popen(
    [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
    cwd=str(INST),
    startupinfo=hidden_desktop_startupinfo(),
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("spawned pid", proc.pid, flush=True)


def last_mapdata_line():
    try:
        txt = (INST / "poc_result.txt").read_text(errors="replace")
    except OSError:
        return "(no poc_result)"
    lines = [ln for ln in txt.splitlines() if "[mapdata]" in ln]
    return lines[-1] if lines else "(no mapdata line)"


async def wait_resume(M, frame_before, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = M.state.s
        if s is not None and s.current_frame < frame_before:
            f1 = s.current_frame
            await asyncio.sleep(2.0)
            s2 = M.state.s
            if s2 is not None and s2.current_frame > f1:
                return f1
        await asyncio.sleep(1.0)
    raise RuntimeError("state did not resume")


async def do_restart(M, nonce):
    s = M.state.s
    frame_before = s.current_frame if s else 0
    REQ_TMP.write_text(nonce + "\n")
    os.replace(REQ_TMP, REQ)
    t0 = time.time()
    while time.time() - t0 < 60:
        if DONE.exists() and nonce in DONE.read_text(errors="replace"):
            break
        await asyncio.sleep(0.5)
    else:
        raise RuntimeError("restart_done timeout for " + nonce)
    t_done = time.time() - t0
    f1 = await wait_resume(M, frame_before)
    t_resume = time.time() - t0
    print("RESTART %s: done=%.1fs resume=%.1fs new_frame=%d (before=%d)"
          % (nonce, t_done, t_resume, f1, frame_before), flush=True)
    return t_resume


async def main():
    M = Manager(address="127.0.0.1", port=14648)
    M.poll_frequency = 5
    M.start()
    try:
        ok = await wait_for_match_async(timeout=300, ws_port=14648, manager=M)
        print("match started:", ok, flush=True)
        if not ok:
            return 1
        await asyncio.sleep(20)
        for i in range(1, 4):
            await do_restart(M, "n%d" % i)
            await asyncio.sleep(10)
        # phase B: map hot-swap
        map_ini = INST / "spawnmap.ini"
        bak = INST / "spawnmap.orig.bak"
        if not bak.exists():
            shutil.copy2(map_ini, bak)
        shutil.copy2(DRY_HEAT, map_ini)
        before = last_mapdata_line()
        await do_restart(M, "mapswap")
        await asyncio.sleep(10)
        after = last_mapdata_line()
        print("MAPDATA before:", before, flush=True)
        print("MAPDATA after :", after, flush=True)
        shutil.copy2(bak, map_ini)
        print("spawnmap.ini restored", flush=True)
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
