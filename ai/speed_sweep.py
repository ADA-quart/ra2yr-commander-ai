"""在正在运行的对局里标定不同 speed byte 的真实帧率（会临时写游戏内存，测完还原）。

原理（vera20k 逆向 + 本机实测）：
  DAT_00a8eb60 是 live speed byte，Main_Tick 每帧读取它决定末尾等待几个 16ms 桶。
  在本地遭遇战中直接改写它即可让引擎改变节拍，无需重启游戏。

流程：读原值 → 依次写入每个测试值 → 每个值采样 N 秒 → 还原原值。

用法：
    python speed_sweep.py                      # 默认测 0 / 1 / 3，各 8 秒
    python speed_sweep.py --values 0,2,6 --seconds 10
"""

import argparse
import ctypes
import statistics
import struct
import subprocess
import sys
import time
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
PROCESS_VM_READ = 0x0010
PROCESS_VM_WRITE = 0x0020
PROCESS_VM_OPERATION = 0x0008
PROCESS_QUERY_INFORMATION = 0x0400

ADDR_SPEED_BYTE = 0x00A8EB60
ADDR_FRAME_COUNTER = 0x00A8ED84


def find_pid():
    out = subprocess.run(
        ["tasklist", "/FI", "IMAGENAME eq gamemd.exe", "/FO", "CSV", "/NH"],
        capture_output=True, text=True, timeout=15,
    ).stdout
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
    n = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(wintypes.HANDLE(h), ctypes.c_void_p(addr), buf,
                               ctypes.c_size_t(4), ctypes.byref(n))
    if not ok or n.value != 4:
        return None
    return struct.unpack("<I", buf.raw)[0]


def write_u32(h, addr, value):
    buf = struct.pack("<I", value)
    n = ctypes.c_size_t(0)
    ok = k32.WriteProcessMemory(wintypes.HANDLE(h), ctypes.c_void_p(addr), buf,
                                ctypes.c_size_t(4), ctypes.byref(n))
    return bool(ok) and n.value == 4


def measure(h, seconds, hz=20.0):
    period = 1.0 / hz
    end = time.monotonic() + seconds
    samples = []
    while time.monotonic() < end:
        v = read_u32(h, ADDR_FRAME_COUNTER)
        if v is not None:
            samples.append((time.monotonic(), v))
        time.sleep(period)
    if len(samples) < 3:
        return None
    (t0, v0), (t1, v1) = samples[0], samples[-1]
    rate = (v1 - v0) / (t1 - t0) if t1 > t0 else float("nan")

    intervals = []
    lt, lv = samples[0]
    for t, v in samples[1:]:
        if v != lv:
            intervals.append((t - lt) * 1000.0 / max(1, v - lv))
            lt, lv = t, v
    med = statistics.median(intervals) if intervals else None
    return rate, med, (max(intervals) if intervals else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", default="0,1,3")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--pid", type=int, default=None)
    args = ap.parse_args()

    pid = args.pid or find_pid()
    if pid is None:
        print("找不到 gamemd.exe")
        return 1

    h = k32.OpenProcess(
        PROCESS_VM_READ | PROCESS_VM_WRITE | PROCESS_VM_OPERATION | PROCESS_QUERY_INFORMATION,
        False, pid)
    if not h:
        print("OpenProcess 失败（写入需要更高权限）")
        return 1

    original = read_u32(h, ADDR_SPEED_BYTE)
    print(f"pid={pid}  原始 speed byte = {original}")

    baseline = measure(h, 3.0)
    if baseline is None:
        print("警告：帧计数器不变化 —— 当前可能不在对局中")
    else:
        print(f"  当前帧率 ≈ {baseline[0]:.1f} 帧/秒\n")

    results = []
    try:
        for token in args.values.split(","):
            v = int(token.strip())
            if not write_u32(h, ADDR_SPEED_BYTE, v):
                print(f"写入 {v} 失败，跳过")
                continue
            time.sleep(0.5)
            res = measure(h, args.seconds)
            if res is None:
                print(f"speed byte {v}: 采集失败")
                continue
            rate, med, mx = res
            nominal = "自由跑" if v == 0 else f"{v}x16ms 名义 {1000/(v*16):.1f}/秒"
            extra = f"   帧间隔中位 {med:.2f}ms / max {mx:.2f}ms" if med else ""
            print(f"speed byte {v} ({nominal}): 实测 {rate:7.2f} 帧/秒{extra}")
            results.append((v, rate))
    finally:
        if original is not None:
            write_u32(h, ADDR_SPEED_BYTE, original)
            print(f"\n已还原 speed byte = {original}")
        k32.CloseHandle(wintypes.HANDLE(h))

    if results:
        print("\n标定结果：")
        base = dict(results).get(0)
        for v, rate in results:
            if base and v != 0:
                print(f"  byte {v}: {rate:7.2f}/秒   （自由跑 {base:.2f}/秒 是它的 {base/rate:.2f} 倍）")
            else:
                print(f"  byte {v}: {rate:7.2f}/秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
