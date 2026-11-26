import ctypes, re, struct
import psutil

pid = None
for p in psutil.process_iter(["name"]):
    if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
        pid = p.pid
print("pid:", pid)
if pid:
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
    print("h:", h)
    def rd(a, n):
        b = ctypes.create_string_buffer(n); g = ctypes.c_size_t(0)
        ok = k32.ReadProcessMemory(h, ctypes.c_void_p(a), b, n, ctypes.byref(g))
        return b.raw[:g.value] if ok else None
    def dw(raw, o):
        return struct.unpack_from("<I", raw, o)[0]

    raw = rd(0x00E0D018, 0x50)
    print("--- stack locals ---")
    if raw:
        labs = {0x30: "list.vtbl", 0x34: "list.Items", 0x38: "list.Capacity", 0x3C: "list.IsInit/Alloc", 0x40: "list.Count(bound)", 0x44: "list.CapInc", 0x48: "list.unknown18", 0x50: "arg1 TYPE ptr"}
        for o in range(0x30, 0x64, 4):
            print("  [esp+%02X] %08X  %s" % (o, dw(raw, o - 0x18), labs.get(o, "")))
    T = 0x0EB7DA60
    raw = rd(T, 0x700)
    print("--- TYPE@%08X read: %s ---" % (T, None if raw is None else len(raw)))
    if raw:
        print("vtbl@0=%08X f634=%08X" % (dw(raw, 0), dw(raw, 0x634)))
        for nm, base in (("OVR(0x638)", 0x638), ("PRE(0x654)", 0x654)):
            vt, it, cap = dw(raw, base), dw(raw, base + 4), dw(raw, base + 8)
            bC = raw[base + 0xC]; bD = raw[base + 0xD]
            cnt, ci, u18 = dw(raw, base + 0x10), dw(raw, base + 0x14), dw(raw, base + 0x18)
            print("%s: vt=%08X Items=%08X Cap=%08X IsInit=%02X IsAlloc=%02X Count=%08X CapInc=%08X u18=%08X" % (nm, vt, it, cap, bC, bD, cnt, ci, u18))
            if 0x10000 < it < 0xFFF00000:
                sub = rd(it, 24)
                print("   Items[%08X] -> %s" % (it, sub.hex(" ") if sub else "FAIL"))
        strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", raw[:0x500])]
        print("strings:", strs[:22])
        print("hex 0x620..0x690:")
        for o in range(0x620, 0x690, 16):
            print("  %03X: %s" % (o, raw[o:o+16].hex(" ")))
    k32.CloseHandle(h)

data = open(r"C:\Projects\hsjj\ai\instances\env0\gamemd-spawn-ra2yrcpp.exe", "rb").read()
print("--- exe pattern search ---")
for pat in (bytes.fromhex("0000f03f33333333"), bytes.fromhex("0000f03f"), bytes.fromhex("33333333")):
    hits = []; i = 0
    while len(hits) < 15:
        i = data.find(pat, i)
        if i < 0: break
        hits.append(hex(i + 0x400000)); i += 1
    print("%s -> %d+ hits %s" % (pat.hex(), len(hits), hits[:15]))
