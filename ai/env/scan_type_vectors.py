"""Scan live game memory for corrupted TypeList fields on type objects.

Feeds on the ws state (type class pointers) + ReadProcessMemory:
  TechnoTypeClass+0x634  int        (sentinel -1 / count-like)
  TechnoTypeClass+0x638  TypeList<int> PrerequisiteOverride {vtbl, items, count, cap}
  TechnoTypeClass+0x654  TypeList<int> Prerequisite        {vtbl, items, count, cap}

Anomaly = items in (0, 0x10000)  (the crash signature: garbage pointer)
        | count > 0 and items == 0
        | count > 0x1000

Usage: python -u env/scan_type_vectors.py [--port 14521]
"""
import argparse
import asyncio
import ctypes
import struct
import sys
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyra2yr.manager import Manager  # noqa: E402

k32 = ctypes.windll.kernel32
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400


def find_pid():
    for p in psutil.process_iter(["name"]):
        if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
            return p.pid
    return None


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=14521)
    args = ap.parse_args()

    pid = find_pid()
    if pid is None:
        print("no game process")
        return 1
    h = k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        print("OpenProcess failed")
        return 1

    def rd(addr: int, n: int):
        buf = ctypes.create_string_buffer(n)
        read = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, n,
                                   ctypes.byref(read))
        return buf.raw[:read.value] if ok else None

    M = Manager(address="127.0.0.1", port=args.port)
    M.poll_frequency = 5
    M.start()
    s = None
    for _ in range(80):
        await asyncio.sleep(0.25)
        s = M.state.s
        if s is not None:
            break
    if s is None:
        print("no state")
        return 1
    print("frame:", s.current_frame, "pid:", pid)

    types = list(M.state.query_type_class(p=".+"))
    print("type classes:", len(types))
    n_sentinel = n_has = n_anom = 0
    samples = []
    for t in types:
        base = t.pointer_self
        raw = rd(base, 0x660)
        if raw is None or len(raw) < 0x660:
            continue
        f634 = struct.unpack_from("<I", raw, 0x634)[0]
        vt0 = struct.unpack_from("<I", raw, 0x638)[0]
        it0 = struct.unpack_from("<I", raw, 0x63C)[0]
        ct0 = struct.unpack_from("<I", raw, 0x640)[0]
        vt1 = struct.unpack_from("<I", raw, 0x654)[0]
        it1 = struct.unpack_from("<I", raw, 0x658)[0]
        ct1 = struct.unpack_from("<I", raw, 0x65C)[0]
        if f634 == 0xFFFFFFFF:
            n_sentinel += 1
        else:
            n_has += 1
        bad = ((it0 and it0 < 0x10000) or (ct0 > 0 and it0 == 0)
               or ct0 > 0x1000 or (it1 and it1 < 0x10000)
               or (ct1 > 0 and it1 == 0) or ct1 > 0x1000)
        if bad:
            n_anom += 1
            print("ANOMALY %-38s f634=0x%08x OVR{vt=0x%08x it=0x%08x ct=%d} "
                  "PRE{it=0x%08x ct=%d}"
                  % (t.name[:38], f634, vt0, it0, ct0, it1, ct1))
        elif len(samples) < 4 and any(k in t.name for k in
                                      ("Grizzly", "Wall", "Power Plant",
                                       "Ore Refinery")):
            samples.append("OK %-34s f634=0x%08x OVR{it=0x%08x ct=%d} "
                           "PRE{it=0x%08x ct=%d}"
                           % (t.name[:34], f634, it0, ct0, it1, ct1))
    print("sentinel(-1): %d  has-override-ish: %d  anomalies: %d"
          % (n_sentinel, n_has, n_anom))
    for line in samples:
        print("  " + line)
    k32.CloseHandle(h)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
