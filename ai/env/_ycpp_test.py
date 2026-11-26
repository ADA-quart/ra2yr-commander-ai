"""Functional test for a rebuilt libra2yrcpp.dll (env127, hidden, farm-style).

The dll under test must already be in instances/env127.  Launches the
game exactly like the farm does (instance exe + hidden desktop), keeps
ONE pyra2yr Manager for the whole run (the training loop does the same),
prints frame deltas each 6 s (12 rounds), then stops everything.
Baseline expectation: match starts, ~60 fps.  With
RA2YRCPP_POC_SAVELOAD=1 the patched dll also logs save/load timings.
"""
import asyncio
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import (GameManager,  # noqa: E402
                              hidden_desktop_startupinfo,
                              wait_for_match_async)
from pyra2yr.manager import Manager  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
gm = GameManager(game_dir=INST, ws_port=14648)
gm.stop_game()
gm.ensure_tunnel()
time.sleep(2)

proc = subprocess.Popen(
    [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
    cwd=str(INST),
    startupinfo=hidden_desktop_startupinfo(),
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("spawned pid", proc.pid, flush=True)


async def main():
    M = Manager(address="127.0.0.1", port=14648)
    M.poll_frequency = 5
    M.start()
    try:
        ok = await wait_for_match_async(timeout=300, ws_port=14648,
                                        manager=M)
        print("match started:", ok, flush=True)
        if not ok:
            return 1
        s = M.state.s
        prev = s.current_frame if s else 0
        for i in range(25):
            await asyncio.sleep(6)
            s = M.state.s
            cur = s.current_frame if s else prev
            n = len(s.houses) if s else -1
            print("PROBE %d: frame=%d delta=%d houses=%d"
                  % (i, cur, cur - prev, n), flush=True)
            prev = cur
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=3)
        except Exception:
            pass


def poc_lines():
    logp = INST / "ra2yrcpp.log"
    try:
        with open(logp, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400000))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return
    for ln in data.splitlines():
        if "POC " in ln:
            print(ln.strip()[:200], flush=True)


code = 1
try:
    code = asyncio.run(main())
finally:
    gm.stop_game()
poc_lines()
print("DONE code=%d" % code, flush=True)
sys.exit(code)

