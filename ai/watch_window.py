"""监视 gamemd 窗口状态与帧号，用于判断"失焦是否导致最小化/暂停"。

每 2 秒记录一行：
    时间, 主窗口visible, 主窗口minimized, 是否前台, 游戏帧号

用法：
    python watch_window.py --gamedir C:\\...\\game_ai1 --minutes 10
"""

import argparse
import csv
import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from datetime import datetime

u32 = ctypes.WinDLL("user32", use_last_error=True)
CB = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)


def find_pid():
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq gamemd.exe", "/FO", "CSV", "/NH"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith('"gamemd.exe"'):
            return int([p.strip('"') for p in line.split('","')][1])
    return None


def window_state(pid):
    """返回 (主窗口visible, 主窗口minimized, 游戏是否前台)。"""
    result = {"visible": None, "minimized": None}

    def cb(h, _):
        p = wintypes.DWORD()
        u32.GetWindowThreadProcessId(h, ctypes.byref(p))
        if p.value == pid:
            cls = ctypes.create_unicode_buffer(256)
            u32.GetClassNameW(h, cls, 256)
            if cls.value == "Yuri's Revenge":
                result["visible"] = bool(u32.IsWindowVisible(h))
                result["minimized"] = bool(u32.IsIconic(h))
        return True

    u32.EnumWindows(CB(cb), 0)
    fg = u32.GetForegroundWindow()
    fg_pid = wintypes.DWORD()
    u32.GetWindowThreadProcessId(fg, ctypes.byref(fg_pid))
    return result["visible"], result["minimized"], fg_pid.value == pid


def read_frame(gamedir):
    try:
        with open(os.path.join(gamedir, "ai_state.txt"), "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("frame="):
                    return int(line.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamedir", required=True)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    out_path = os.path.join(args.gamedir, "window_watch.csv")
    end = time.time() + args.minutes * 60
    pid_cache = None
    last = None

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", "pid", "visible", "minimized", "is_foreground", "frame", "d_frame"])
        while time.time() < end:
            pid = find_pid()
            if pid is None:
                time.sleep(args.interval)
                continue
            vis, mini, fg = window_state(pid)
            frame = read_frame(args.gamedir)
            d = "" if last is None else frame - last
            last = frame
            w.writerow([datetime.now().strftime("%H:%M:%S"), pid, vis, mini, fg, frame, d])
            f.flush()
            time.sleep(args.interval)

    print(f"记录结束: {out_path}")


if __name__ == "__main__":
    main()
