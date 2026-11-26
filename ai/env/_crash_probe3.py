import ctypes, re, struct
import psutil

pid = None
for p in psutil.process_iter(["name"]):
    if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
        pid = p.pid
print("pid:", pid)
k32 = ctypes.windll.kernel32
h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
print("h:", h)
def rd(a, n):
    b = ctypes.create_string_buffer(n); g = ctypes.c_size_t(0)
    ok = k32.ReadProcessMemory(h, ctypes.c_void_p(a), b, n, ctypes.byref(g))
    return b.raw[:g.value] if ok else None

T = 0x0EB7DA60
raw = rd(T + 0x5C0, 0x1C0)
print("--- TYPE+0x5C0..0x780 ---")
if raw:
    for o in range(0, 0x1C0, 16):
        print("  %03X: %s" % (0x5C0 + o, raw[o:o+16].hex(" ")))

r2 = rd(T, 0x700)
if r2:
    print("--- strings with offsets ---")
    for m in re.finditer(rb"[ -~]{4,}", r2):
        print("  +%03X: %s" % (m.start(), m.group().decode("latin1")[:60]))

sig32 = bytes.fromhex("000000000000f03f" * 3 + "333333333333eb3f")
sig64 = sig32 + bytes.fromhex("000000000000f03f" * 2 + "000000000000e03f" * 2)
exe = open(r"C:\Projects\hsjj\ai\instances\env0\gamemd-spawn-ra2yrcpp.exe", "rb").read()
for nm, sig in (("sig32", sig32), ("sig64", sig64)):
    hits = []; i = 0
    while len(hits) < 20:
        i = exe.find(sig, i)
        if i < 0: break
        hits.append(hex(i + 0x400000)); i += 1
    print("exe %s hits: %s" % (nm, hits))

print("--- process scan for sig32/sig64 ---")
hits = {}
try:
    p = psutil.Process(pid)
    CH = 0x100000
    total = 0
    for m in p.memory_maps():
        if "r" not in m.perms: continue
        try:
            a0, a1 = (int(x, 16) for x in m.addr.split("-"))
        except Exception:
            continue
        if a1 <= a0 or a1 - a0 > 0x20000000: continue
        off = a0; prev = b""
        while off < a1:
            n = min(CH, a1 - off)
            b = rd(off, n)
            if b is None:
                off += n; prev = b""; continue
            total += len(b)
            d = prev + b; base = off - len(prev)
            j = 0
            while True:
                j = d.find(sig32, j)
                if j < 0: break
                hits[base + j] = "s32"; j += 1
            j = 0
            while True:
                j = d.find(sig64, j)
                if j < 0: break
                hits[base + j] = "s64"; j += 1
            prev = d[-64:]
            off += n
    print("scanned %d MB, hits: %d" % (total // 0x100000, len(hits)))
except Exception as e:
    print("scan fail:", e)
for H in sorted(hits)[:40]:
    B = H - 0x650
    d0 = rd(B, 4)
    v = struct.unpack("<I", d0)[0] if d0 else None
    ex = rd(H - 0x80, 0x200)
    strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", ex)][:8] if ex else []
    print("HIT %08X %s base%08X vtbl?=%s strs=%s" % (H, hits[H], B, ("%08X" % v) if v else "?", strs))
k32.CloseHandle(h)
