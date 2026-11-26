"""读取运行中的 gamemd.exe 的时序状态（只读，不修改游戏）。

地址依据 YuriPlanet/vera20k 对 retail gamemd.exe 的 Ghidra 逆向报告：
  DAT_00a8eb60  live speed byte —— 每帧末尾等待的 16ms 桶数，0 = 不等待（自由跑）
  DAT_00887350  Main_Tick 每帧写入的等待预算（正常情况下等于 speed byte）
  GetRadarTimer @ 0x006C8C40 = timeGetTime() >> 4  →  一个桶 = 16 ms

除了读这两个变量，还会对数据段做两次快照对比，找出真正在递增的帧计数器，
从而实测「墙钟帧率」——这是逆向文档里标注为尚未测量的一项。

用法：
    python probe_gamemd_timing.py            # 自动找 gamemd.exe
    python probe_gamemd_timing.py 12345      # 指定 pid
"""

import ctypes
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

SCAN_BASE = 0x00800000
SCAN_SIZE = 0x00300000  # 3 MB，覆盖已知全局变量所在的区间
CHUNK = 0x10000
SCAN_SECONDS = 10.0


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
                continue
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
        wintypes.HANDLE(h), ctypes.c_void_p(addr), buf, ctypes.c_size_t(size), ctypes.byref(read)
    )
    if not ok or read.value != size:
        return None
    return buf.raw


def read_u32(h, addr: int):
    b = read_mem(h, addr, 4)
    return None if b is None else struct.unpack("<I", b)[0]


def snapshot(h, base: int, size: int) -> dict[int, bytes]:
    out: dict[int, bytes] = {}
    for off in range(0, size, CHUNK):
        blk = read_mem(h, base + off, CHUNK)
        if blk is not None:
            out[base + off] = blk
    return out


def main() -> int:
    pid = int(sys.argv[1]) if len(sys.argv) > 1 else find_pid()
    if pid is None:
        print("找不到 gamemd.exe，先把游戏跑起来（并且要进到对局里）")
        return 1

    h = open_process(pid)
    print(f"attached pid={pid}")

    speed = read_u32(h, ADDR_SPEED_BYTE)
    budget = read_u32(h, ADDR_WAIT_BUDGET)
    print(f"live speed byte @0x{ADDR_SPEED_BYTE:08X} = {speed}")
    print(f"wait  budget    @0x{ADDR_WAIT_BUDGET:08X} = {budget}")
    if speed is not None and speed <= 6:
        print(f"  → 每帧至少等待 {speed} × 16ms = {speed * 16} ms"
              f"（名义上限 {1000 / (speed * 16):.1f} 帧/秒）" if speed else
              "  → speed byte 0：不等待，自由跑（上限由 CPU/渲染决定）")
    else:
        print("  → 该值不合法，多半是还没进入真正的对局（停在载入界面或主菜单）")

    print(f"\n扫描 0x{SCAN_BASE:08X} 起 {SCAN_SIZE // 0x10000} 个块，间隔 {SCAN_SECONDS:.0f} 秒做两次快照…")
    snap1 = snapshot(h, SCAN_BASE, SCAN_SIZE)
    time.sleep(SCAN_SECONDS)
    snap2 = snapshot(h, SCAN_BASE, SCAN_SIZE)

    deltas: dict[int, int] = {}
    candidates: list[tuple[int, int, int, int]] = []
    for base in sorted(set(snap1) & set(snap2)):
        a, b = snap1[base], snap2[base]
        for off in range(0, CHUNK - 4, 4):
            x = struct.unpack_from("<i", a, off)[0]
            y = struct.unpack_from("<i", b, off)[0]
            if x < 0 or y < 0:
                continue
            d = y - x
            if 20 <= d <= 5000:
                deltas[d] = deltas.get(d, 0) + 1
                candidates.append((base + off, x, y, d))

    print(f"可读块 {len(snap1)}/{SCAN_SIZE // CHUNK}，候选递增变量 {len(candidates)} 个")
    print("最常见的增量（top 8）：")
    for d, n in sorted(deltas.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  +{d:<6} 出现 {n} 次   ≈ {d / SCAN_SECONDS:.1f}/秒")

    # 帧计数器应该是「每次快照都在稳定递增、且数量级合理」的那个
    print("\n最可能的帧计数器（按增量接近常见帧率排序）：")
    ranked = sorted(candidates, key=lambda c: -c[3])
    for addr, x, y, d in ranked[:10]:
        print(f"  0x{addr:08X}: {x} → {y}  (+{d}, ≈{d / SCAN_SECONDS:.1f}/秒)")

    k32.CloseHandle(wintypes.HANDLE(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
