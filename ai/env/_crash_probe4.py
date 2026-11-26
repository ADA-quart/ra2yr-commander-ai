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
raw = rd(T + 0x780, 0x100)
print("--- TYPE+0x780..0x880 ---")
if raw:
    for o in range(0, 0x100, 16):
        print("  %03X: %s" % (0x780 + o, raw[o:o+16].hex(" ")))

def db(x):
    return struct.unpack("<d", struct.pack("<Q", x))[0]
vals = [0x3FF0000000000000, 0x3FF0000000000000, 0x3FF0000000000000, 0x3FEB333333333333,
        0x3FF0000000000000, 0x3FF0000000000000, 0x3FE0000000000000, 0x3FE0000000000000,
        0x3FE0000000000000, 0x4000000000000000, 0x3FF0000000000000, 0x3FF0000000000000]
sig12 = b"".join(struct.pack("<Q", v) for v in vals)
sig6a = sig12[:48]
sig6b = sig12[48:96]
print("--- scan (12-double sig) ---")
hits = []
try:
    p = psutil.Process(pid)
    CH = 0x100000
    total = 0
    for m in p.memory_maps():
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
                j = d.find(sig12, j)
                if j < 0: break
                hits.append(base + j); j += 1
            prev = d[-64:]
            off += n
    print("scanned %d MB, sig12 hits: %d" % (total // 0x100000, len(hits)))
except Exception as e:
    print("scan fail:", e)
for H in hits[:50]:
    B = H - 0x650
    ex = rd(H - 0x680, 0x80)
    strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", ex)][:6] if ex else []
    print("HIT %08X base%08X strs=%s" % (H, B, strs))
k32.CloseHandle(h)
