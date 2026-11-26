import ctypes, re, struct
import psutil

pid = None
for p in psutil.process_iter(["name"]):
    if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
        pid = p.pid
k32 = ctypes.windll.kernel32
h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
def rd(a, n):
    b = ctypes.create_string_buffer(n); g = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(a), b, n, ctypes.byref(g))
    return b.raw[:g.value] if ok else None

from ctypes import wintypes
class MBI(ctypes.Structure):
    _fields_ = [("BaseAddress", ctypes.c_void_p), ("AllocationBase", ctypes.c_void_p),
                ("AllocationProtect", wintypes.DWORD), ("RegionSize", ctypes.c_size_t),
                ("State", wintypes.DWORD), ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD)]

def find_ptr(ptr):
    pat = struct.pack("<I", ptr)
    res = []
    mbi = MBI(); addr = 0
    while addr < 0x7FFF0000 and len(res) < 40:
        r = k32.VirtualQueryEx(h, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi))
        if not r: break
        base = mbi.BaseAddress or 0; size = mbi.RegionSize
        prot = mbi.Protect & 0xFF
        if mbi.State == 0x1000 and prot in (2, 4, 8, 0x20, 0x40, 0x80) and 0 < size <= 0x20000000:
            off = base
            while off < base + size and len(res) < 40:
                n = min(0x100000, base + size - off)
                b = rd(off, n)
                if b is None: off += n; continue
                j = 0
                while True:
                    j = b.find(pat, j)
                    if j < 0: break
                    res.append(off + j); j += 1
                off += n
        addr = base + size if size else addr + 0x1000
    return res

for T, tag in ((0x0EB7DA60, "GAWALL"), (0x0FA7A6C0, "FA7")):
    hits = find_ptr(T)
    print("=== ptr to %s found at %d places ===" % (tag, len(hits)))
    for H in hits[:12]:
        ctx = rd(H - 0x20, 0x60)
        ds = " ".join("%08X" % struct.unpack_from("<I", ctx, i)[0] for i in range(0, 0x60, 4)) if ctx else "?"
        print("  %08X: %s" % (H, ds))
        # try interpret as array of type pointers: check neighbors point to objects with vtbl 0x7Exxxx
        arr = rd(H - 0x40, 0x100)
        if arr:
            print("     as array:", [("%08X" % struct.unpack_from("<I", arr, i)[0]) for i in range(0, 0x100, 4)][:20])

# dump neighbor types around GAWALL hit array
print("=== neighbor type field compare ===")
raw = rd(0x0EB7DA60, 0x10)
hits = find_ptr(0x0EB7DA60)
for H in hits[:3]:
    arr = rd(H - 0x80, 0x180)
    if not arr: continue
    for i in range(0, 0x180, 4):
        v = struct.unpack_from("<I", arr, i)[0]
        if 0x0E000000 < v < 0x0FF00000 and v != 0x0EB7DA60:
            rr = rd(v + 0x630, 0x40)
            if rr:
                nm = rd(v, 0x80)
                strs = [s.decode("latin1") for s in re.findall(rb"[A-Z][A-Z0-9]{3,}", nm or b"")][:3]
                print("  arr+%03X -> %08X %s" % (i - 0x80, v, strs))
                print("      +630: %s" % rr.hex(" "))
k32.CloseHandle(h)
