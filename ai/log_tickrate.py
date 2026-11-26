"""后台记录 gamemd.exe 的逻辑帧率（只读，不修改游戏）。

每秒采样一次 g_CurrentFrameCounter @0x00A8ED84 与 live speed byte @0x00A8EB60，
追加写入 CSV。这样无论什么时候开始对局，帧率都会被自动记录下来，
不需要人和测量脚本对时机。

用法：
    python log_tickrate.py --minutes 60
    python log_tickrate.py --minutes 10 --out logs/my.csv
"""

import argparse
import csv
import ctypes
import os
import struct
import subprocess
import sys
import time
from ctypes import wintypes
from datetime import datetime

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400

ADDR_SPEED_BYTE = 0x00A8EB60
ADDR_FRAME_COUNTER = 0x00A8ED84


def find_pid():
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq gamemd.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except Exception:
        return None
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == "gamemd.exe":
            try:
                return int(parts[1])
            except ValueError:
                pass
    return None


def read_u32(h, addr):
    buf = ctypes.create_string_buffer(4)
    read = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(
        wintypes.HANDLE(h), ctypes.c_void_p(addr), buf,
        ctypes.c_size_t(4), ctypes.byref(read),
    )
    if not ok or read.value != 4:
        return None
    return struct.unpack("<I", buf.raw)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60.0)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.out is None:
        os.makedirs(os.path.join(os.path.dirname(__file__), "logs"), exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out = os.path.join(os.path.dirname(__file__), "logs", f"tickrate-{stamp}.csv")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    fh = open(args.out, "w", newline="", encoding="utf-8")
    w = csv.writer(fh)
    w.writerow(["wall_time", "pid", "frame", "speed_byte", "delta_frames"])

    h = None
    pid = None
    last_frame = None
    t_end = time.monotonic() + args.minutes * 60

    while time.monotonic() < t_end:
        if h is None:
            pid = find_pid()
            if pid:
                h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
                if h:
                    last_frame = None
                    print(f"[{datetime.now():%H:%M:%S}] attached pid={pid} → {args.out}", flush=True)
                else:
                    h = None

        if h is not None:
            frame = read_u32(h, ADDR_FRAME_COUNTER)
            speed = read_u32(h, ADDR_SPEED_BYTE)
            if frame is None:            # 进程退出或读不到
                k32.CloseHandle(wintypes.HANDLE(h))
                h, pid, last_frame = None, None, None
            else:
                delta = "" if last_frame is None else frame - last_frame
                last_frame = frame
                w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), pid, frame, speed, delta])
                fh.flush()
        time.sleep(args.interval)

    fh.close()
    if h is not None:
        k32.CloseHandle(wintypes.HANDLE(h))
    print(f"记录结束：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
