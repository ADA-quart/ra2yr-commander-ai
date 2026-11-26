"""Hidden-desktop launch test on env127: the game must never appear on the
interactive desktop; its window lives on an invisible one."""
import ctypes, subprocess, sys, time, os
from ctypes import wintypes
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import GameManager

u32 = ctypes.windll.user32
DESKTOP_ALL_ACCESS = 0x000F01FF
hdesk = u32.CreateDesktopW("RA2FarmTest", None, None, 0, DESKTOP_ALL_ACCESS, None)
print("desktop handle:", hdesk, flush=True)

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
gm = GameManager(game_dir=INST, ws_port=14648)
gm.stop_game()
gm.ensure_tunnel()
time.sleep(2)

si = subprocess.STARTUPINFO()
si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
si.wShowWindow = 0  # SW_HIDE
si.lpDesktop = "RA2FarmTest"
proc = subprocess.Popen(
    [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
    cwd=str(INST), startupinfo=si,
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("spawned pid", proc.pid, flush=True)

# watch 100 s: interactive desktop must NOT ever expose a visible window
# for this pid; the hidden desktop SHOULD have the game window.
def windows_of(pid, desktop=None):
    res = []
    @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        wpid = wintypes.DWORD()
        u32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
        if wpid.value == pid:
            res.append((hwnd, bool(u32.IsWindowVisible(hwnd))))
        return True
    if desktop:
        u32.EnumDesktopWindows(desktop, cb, 0)
    else:
        u32.EnumWindows(cb, 0)
    return res

t0 = time.time()
seen_visible_interactive = False
seen_on_hidden = 0
while time.time() - t0 < 100:
    interactive = windows_of(proc.pid, None)
    vis = [h for h, v in interactive if v]
    if vis:
        seen_visible_interactive = True
    hid = windows_of(proc.pid, hdesk)
    seen_on_hidden = max(seen_on_hidden, len(hid))
    time.sleep(0.2)

print("interactive desktop visible windows seen:", seen_visible_interactive, flush=True)
print("windows found on hidden desktop:", seen_on_hidden, flush=True)

# does the game actually run? probe its ws
import asyncio
from pyra2yr.manager import Manager

async def probe():
    M = Manager(address="127.0.0.1", port=14648)
    M.poll_frequency = 5
    M.start()
    s = None
    t = time.time()
    while time.time() - t < 60:
        s = M.state.s
        if s is not None and s.current_frame > 0:
            break
        await asyncio.sleep(0.5)
    if s is None or s.current_frame == 0:
        print("PROBE: NO STATE / frame 0", flush=True)
        os._exit(1)
    f1 = s.current_frame
    await asyncio.sleep(6)
    f2 = M.state.s.current_frame
    print("PROBE: frame %d -> %d  fps=%.0f" % (f1, f2, (f2 - f1) / 6.0), flush=True)

asyncio.run(probe())
gm.stop_game()
print("DONE", flush=True)
os._exit(0)
