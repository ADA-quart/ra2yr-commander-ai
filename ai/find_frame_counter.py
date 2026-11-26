"""从 gamemd.exe 的机器码里反解出 g_CurrentFrameCounter 的地址（只读）。

思路：vera20k 的 Ghidra 报告指出，逻辑帧计数器在 Main_Tick 的
0x0055DE73..0x0055DE81 区间被递增。该区间是一条 load/add/store 序列，
其中会出现两次同一个数据段地址（读一次、写一次）。
把这些出现在指令里的、落在数据段范围的 32 位地址提取出来，就是候选全局变量。

用法：
    python find_frame_counter.py            # 自动找 gamemd.exe
    python find_frame_counter.py --bytes 48 # 多看几个字节
"""

import argparse
import ctypes
import struct
import subprocess
import sys
from ctypes import wintypes

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400

CODE_ADDR = 0x0055DE60
DATA_LO, DATA_HI = 0x00800000, 0x00C00000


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


def read_mem(h, addr, size):
    buf = ctypes.create_string_buffer(size)
    read = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(
        wintypes.HANDLE(h), ctypes.c_void_p(addr), buf,
        ctypes.c_size_t(size), ctypes.byref(read),
    )
    if not ok or read.value != size:
        return None
    return buf.raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--bytes", type=int, default=40)
    args = ap.parse_args()

    pid = args.pid or find_pid()
    if pid is None:
        print("找不到 gamemd.exe")
        return 1
    h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        print("OpenProcess 失败")
        return 1

    code = read_mem(h, CODE_ADDR, args.bytes)
    if code is None:
        print(f"读取代码段 0x{CODE_ADDR:08X} 失败")
        return 1

    print(f"代码 0x{CODE_ADDR:08X} 起 {args.bytes} 字节：")
    for i in range(0, len(code), 16):
        chunk = code[i:i + 16]
        hexs = " ".join(f"{b:02X}" for b in chunk)
        print(f"  0x{CODE_ADDR + i:08X}  {hexs}")

    print("\n指令里出现的数据段地址候选：")
    seen = {}
    for off in range(0, len(code) - 3):
        val = struct.unpack_from("<I", code, off)[0]
        if DATA_LO <= val < DATA_HI:
            seen.setdefault(val, []).append(off)
    for addr, offs in sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        mark = "  ← 出现两次，很像帧计数器" if len(offs) >= 2 else ""
        print(f"  0x{addr:08X}  出现在偏移 {[hex(CODE_ADDR + o) for o in offs]}{mark}")

    k32.CloseHandle(wintypes.HANDLE(h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
