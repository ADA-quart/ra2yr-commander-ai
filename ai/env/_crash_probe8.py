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

T = 0x0EB7DA60
d = rd(T, 0x700)
print("GAWALL strings:", [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", d[:0x300])][:8])
print("GAWALL +0x638: %s" % d[0x638:0x654].hex(" "))
print("GAWALL +0x654: %s" % d[0x654:0x670].hex(" "))
print()
reg = rd(0x0D945E04 - 0x60, 0x140)
entries = []
if reg:
    for i in range(0, 0x140, 4):
        v = struct.unpack_from("<I", reg, i)[0]
        if 0x0E000000 < v < 0x10000000:
            entries.append(v)
print("registry-ish entries:", ["%08X" % x for x in entries][:40])
for v in entries[:36]:
    nm = rd(v, 0x80)
    strs = [s.decode("latin1") for s in re.findall(rb"[A-Z][A-Z0-9_]{3,}", nm or b"")][:2]
    f = rd(v + 0x630, 0x40)
    if f:
        f634 = struct.unpack_from("<I", f, 4)[0]
        ovr = f[0x638-0x630:0x654-0x630].hex(" ")
        pre = f[0x654-0x630:0x670-0x630].hex(" ")
        print("%08X %-14s f634=%08X OVR[%s] PRE[%s]" % (v, ",".join(strs)[:14], f634, ovr, pre))
k32.CloseHandle(h)
