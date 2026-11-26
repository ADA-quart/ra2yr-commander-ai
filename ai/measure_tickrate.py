"""实测 gamemd.exe 的真实帧率（只读，不修改游戏进程）。

背景（依据 YuriPlanet/vera20k 对 retail gamemd.exe 的 Ghidra 逆向）：
  Main_Tick @ 0x0055D360 每帧末尾等待 speed_byte × 16ms
  GetRadarTimer @ 0x006C8C40 = timeGetTime() >> 4   → 一个桶 = 16 ms
  DAT_00a8eb60 = live speed byte（0 = 不等待，自由跑）
  名义帧率 = 1000 / (speed_byte × 16)，但真实值受桶量化与本帧工作耗时影响，必须实测。

本工具做两件事：
  1. 扫描数据段，找出「在稳定递增的 32 位计数器」—— 其中包含逻辑帧计数器；
  2. 对排名靠前的候选做细粒度采样，给出每秒增量与帧间隔抖动。

用法：
    python measure_tickrate.py                  # 自动找 gamemd.exe，测 10 秒
    python measure_tickrate.py --seconds 20
    python measure_tickrate.py --pid 12345 --top 8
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
PROCESS_QUERY_INFORMATION = 0x0400

ADDR_SPEED_BYTE = 0x00A8EB60
ADDR_WAIT_BUDGET = 0x00887350
# g_CurrentFrameCounter：由 Main_Tick 的 0x0055DE75 (读) / 0x0055DE83 (写) 反解得到
ADDR_FRAME_COUNTER = 0x00A8ED84

SCAN_BASE = 0x00800000
SCAN_SIZE = 0x00300000
CHUNK = 0x10000


def find_pid() -> int | None:
    try:
        out = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq gamemd.exe", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=15,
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


def open_process(pid: int):
    h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        raise OSError(f"OpenProcess({pid}) 失败: {ctypes.get_last_error()}")
    return h


def read_mem(h, addr: int, size: int) -> bytes | None:
    buf = ctypes.create_string_buffer(size)
    read = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(
        wintypes.HANDLE(h), ctypes.c_void_p(addr), buf,
        ctypes.c_size_t(size), ctypes.byref(read),
    )
    if not ok or read.value != size:
        return None
    return buf.raw


def read_u32(h, addr: int):
    b = read_mem(h, addr, 4)
    return None if b is None else struct.unpack("<I", b)[0]


def scan_snapshot(h) -> dict[int, bytes]:
    out: dict[int, bytes] = {}
    for off in range(0, SCAN_SIZE, CHUNK):
        blk = read_mem(h, SCAN_BASE + off, CHUNK)
        if blk is not None:
            out[SCAN_BASE + off] = blk
    return out


def find_counters(h, seconds: float, top: int):
    s1 = scan_snapshot(h)
    time.sleep(seconds)
    s2 = scan_snapshot(h)

    hits = []
    for base in sorted(set(s1) & set(s2)):
        a, b = s1[base], s2[base]
        for off in range(0, CHUNK - 4, 4):
            x = struct.unpack_from("<i", a, off)[0]
            y = struct.unpack_from("<i", b, off)[0]
            if 0 <= x < y and 20 <= (y - x) <= 20000:
                hits.append((base + off, x, y, (y - x) / seconds))
    hits.sort(key=lambda t: -t[3])
    return hits[:top], len(s1)


def sample_rate(h, addr: int, seconds: float, hz: float = 50.0):
    """对单个地址细粒度采样，返回 (平均帧率, 最小间隔ms, 中位间隔ms, 最大间隔ms)。"""
    period = 1.0 / hz
    t_end = time.monotonic() + seconds
    samples: list[tuple[float, int]] = []
    while time.monotonic() < t_end:
        v = read_u32(h, addr)
        if v is not None:
            samples.append((time.monotonic(), v))
        time.sleep(period)

    if len(samples) < 3:
        return None

    t0, v0 = samples[0]
    t1, v1 = samples[-1]
    rate = (v1 - v0) / (t1 - t0) if t1 > t0 else float("nan")

    intervals = []
    last_t, last_v = samples[0]
    for t, v in samples[1:]:
        if v != last_v:
            intervals.append((t - last_t) * 1000.0 / max(1, v - last_v))
            last_t, last_v = t, v
    if not intervals:
        return rate, None, None, None
    return rate, min(intervals), statistics.median(intervals), max(intervals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--addr", default=None, help="直接采样指定地址（十六进制），默认用已知的帧计数器")
    args = ap.parse_args()

    pid = args.pid or find_pid()
    if pid is None:
        print("找不到 gamemd.exe —— 先把游戏跑起来，并且要进入真正的对局（菜单/载入界面不跑模拟）")
        return 1

    h = open_process(pid)
    print(f"attached pid={pid}")

    speed = read_u32(h, ADDR_SPEED_BYTE)
    budget = read_u32(h, ADDR_WAIT_BUDGET)
    print(f"live speed byte = {speed}    wait budget = {budget}")
    if isinstance(speed, int) and speed <= 6:
        if speed == 0:
            print("  → 名义上不等待（自由跑），上限由 CPU/渲染决定")
        else:
            print(f"  → 名义 {speed}×16ms = {speed * 16}ms/帧 ≈ {1000 / (speed * 16):.1f} 帧/秒")
    else:
        print("  → 不在对局中（模拟未运行）")

    # 已知 g_CurrentFrameCounter 地址时，直接采样（比全段扫描快且准）
    if args.addr is None:
        addr = ADDR_FRAME_COUNTER
        print(f"\n直接采样 g_CurrentFrameCounter @0x{addr:08X}，{args.seconds:.0f} 秒…")
        res = sample_rate(h, addr, args.seconds, hz=100.0)
        if not res or res[0] is None:
            print("  采样失败")
        else:
            rate, lo, med, hi = res
            print(f"  逻辑帧率 = {rate:.2f} 帧/秒")
            if med is not None:
                print(f"  帧间隔   min {lo:.2f}ms / 中位 {med:.2f}ms / max {hi:.2f}ms")
                print(f"  折算     单实例每秒钟 {rate:.1f} 个决策点（若每帧决策）")
        k32.CloseHandle(wintypes.HANDLE(h))
        return 0

    print(f"\n[1/2] 扫描 {SCAN_SIZE // CHUNK} 个块，间隔 {args.seconds:.0f}s 找递增计数器…")
    hits, readable = find_counters(h, args.seconds, args.top)
    print(f"可读块 {readable}/{SCAN_SIZE // CHUNK}，候选 {len(hits)} 个：")
    if not hits:
        print("  没找到 —— 多半是没在跑对局（菜单界面不跑模拟）")
        k32.CloseHandle(wintypes.HANDLE(h))
        return 1
    for addr, x, y, rate in hits:
        print(f"  0x{addr:08X}  {x} → {y}   +{y - x}  ≈ {rate:8.2f}/秒")

    print(f"\n[2/2] 对排名前 {min(3, len(hits))} 个候选细粒度采样 5 秒…")
    for addr, _, _, _ in hits[:min(3, len(hits))]:
        res = sample_rate(h, addr, 5.0)
        if not res or res[0] is None:
            print(f"  0x{addr:08X}  采样失败")
            continue
        rate, lo, med, hi = res
        if med is None:
            print(f"  0x{addr:08X}  5 秒内没有变化（≈{rate:.2f}/秒）")
        else:
            print(f"  0x{addr:08X}  {rate:8.2f}/秒   帧间隔 min {lo:.1f}ms / 中位 {med:.1f}ms / max {hi:.1f}ms")

    k32.CloseHandle(wintypes.HANDLE(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
