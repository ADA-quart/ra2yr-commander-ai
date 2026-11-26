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

for B, tag in ((0x0FA7A6C0, "FA7-guess"), (0x0FA7A070, "FA7-guess-0x650"), (0x0FA79070, "FA7-0x1600")):
    r = rd(B, 0x60)
    print("--- %s @%08X ---" % (tag, B))
    if r:
        print("  first dwords:", " ".join("%08X" % struct.unpack_from("<I", r, i)[0] for i in range(0, 0x20, 4)))
        print("  strings64:", [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", r)][:6])

B = 0x0FA7A6C0
r = rd(B, 0x500)
print("--- FA7A6C0 strings 0..0x500 ---")
if r:
    for m in re.finditer(rb"[ -~]{4,}", r):
        print("  +%03X: %s" % (m.start(), m.group().decode("latin1")[:60]))
    print("--- FA7A6C0 vtbl/head ---")
    print("  vtbl@0=%08X" % struct.unpack_from("<I", r, 0)[0])
r = rd(B + 0x5C0, 0x1D0)
print("--- FA7A6C0 +0x5C0..0x790 ---")
if r:
    for o in range(0, 0x1D0, 16):
        print("  %03X: %s" % (0x5C0 + o, r[o:o+16].hex(" ")))
k32.CloseHandle(h)
