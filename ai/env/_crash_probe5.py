import ctypes, re, struct
from ctypes import wintypes
import psutil

pid = None
for p in psutil.process_iter(["name"]):
    if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
        pid = p.pid
print("pid:", pid)
k32 = ctypes.windll.kernel32
h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
print("h:", h)

class MBI(ctypes.Structure):
    _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                ("AllocationProtect", wintypes.DWORD), ("RegionSize", ctypes.c_size_t),
                ("State", wintypes.DWORD), ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD)]

def rd(a, n):
    b = ctypes.create_string_buffer(n); g = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(a), b, n, ctypes.byref(g))
    return b.raw[:g.value] if ok else None

vals = [0x3FF0000000000000]*3 + [0x3FEB333333333333] + [0x3FF0000000000000]*2 + [0x3FE0000000000000]*3 + [0x4000000000000000] + [0x3FF0000000000000]*2
sig12 = b"".join(struct.pack("<Q", v) for v in vals)
sig6 = sig12[:32]
hits12, hits6 = [], []
mbi = MBI()
addr = 0
total = 0
CH = 0x100000
while addr < 0x7FFF0000:
    r = k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi))
    if not r:
        break
    base = mbi.BaseAddress or 0
    size = mbi.RegionSize
    prot = mbi.Protect & 0xFF
    if mbi.State == 0x1000 and prot in (2, 4, 8, 0x20, 0x40, 0x80) and 0 < size <= 0x20000000:
        off = base; prev = b""
        while off < base + size:
            n = min(CH, base + size - off)
            b = rd(off, n)
            if b is None:
                off += n; prev = b""; continue
            total += len(b)
            d = prev + b; b0 = off - len(prev)
            j = 0
            while True:
                j = d.find(sig12, j)
                if j < 0: break
                hits12.append(b0 + j); j += 1
            j = 0
            while True:
                j = d.find(sig6, j)
                if j < 0: break
                hits6.append(b0 + j); j += 1
            prev = d[-64:]
            off += n
    nxt = base + size if size else addr + 0x1000
    addr = nxt

print("scanned %d MB | sig12 %d | sig6 %d" % (total // 0x100000, len(hits12), len(hits6)))
for H in hits12[:40]:
    B = H - 0x650
    ex = rd(H - 0x680, 0x80)
    strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", ex)][:6] if ex else []
    print("H12 %08X base%08X strs=%s" % (H, B, strs))
for H in hits6[:60]:
    ex = rd(H - 0x680, 0x80)
    strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", ex)][:6] if ex else []
    print("H6  %08X base%08X strs=%s" % (H, H - 0x650, strs))
k32.CloseHandle(h)
