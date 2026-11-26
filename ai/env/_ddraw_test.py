"""Prove the patched cnc-ddraw (hide_window=true) never shows the game
window on the NORMAL desktop (no hidden-desktop launch involved).

Spawns env127's game with a plain Popen, watches the interactive desktop
for 100 s (any visible window for this pid?), then probes the ws for the
frame rate.  Expected: window exists but is NEVER visible; fps ~60.
"""
import asyncio
import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import GameManager  # noqa: E402
from pyra2yr.manager import Manager  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
u32 = ctypes.windll.user32

gm = GameManager(game_dir=INST, ws_port=14648)
gm.stop_game()
gm.ensure_tunnel()
time.sleep(2)
proc = subprocess.Popen(
    [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
    cwd=str(INST), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("plain-desktop spawn pid", proc.pid, flush=True)


def windows_of(pid):
    res = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        wpid = wintypes.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid:
            res.append((hwnd, bool(u32.IsWindowVisible(hwnd))))
        return True

    u32.EnumWindows(cb, 0)
    return res


t0 = time.time()
ever_visible = False
found = 0
while time.time() - t0 < 100:
    ws = windows_of(proc.pid)
    found = max(found, len(ws))
    if any(v for _, v in ws):
        ever_visible = True
    time.sleep(0.2)
print("window existed:", found > 0, "| EVER VISIBLE:", ever_visible, flush=True)


async def probe():
    M = Manager(address="127.0.0.1", port=14648)
    M.poll_frequency = 5
    M.start()
    s = None
    t = time.time()
    while time.time() - t < 90:
        s = M.state.s
        if s is not None and s.current_frame > 0:
            break
        await asyncio.sleep(0.5)
    if s is None or s.current_frame == 0:
        print("PROBE: NO STATE / frame 0", flush=True)
        raise SystemExit(1)
    f1 = s.current_frame
    await asyncio.sleep(6)
    print("PROBE: fps=%.0f" % ((M.state.s.current_frame - f1) / 6.0),
          flush=True)


try:
    asyncio.run(probe())
    print("DONE", flush=True)
finally:
    # ALWAYS clean up: earlier versions exited via os._exit() on failure and
    # left zombie games that squatted the ws port, breaking every later
    # test (2026-10-16).  kill_by_dir inside stop_game is path-scoped, so
    # other instances (n16 run) are never touched.
    gm.stop_game()
    os._exit(0)
