import collections, ctypes, json, os, re, struct, bisect
import psutil
try:
    import capstone
    HAVE_CS = True
except Exception as e:
    HAVE_CS = False
    print("capstone missing:", e)

base = 0x400000
ENV0 = r"C:\Projects\hsjj\ai\instances\env0"
EXE = os.path.join(ENV0, "gamemd-spawn-ra2yrcpp.exe")
LOG = os.path.join(ENV0, "ra2yrcpp.log")
GAI = r"C:\Projects\hsjj\ai\game_ai1"
SIG = r"C:\Projects\hsjj\ai\vendor\RA2YR_ReSource\signals.json"

print("##### A) run log #####")
try:
    txt = open(LOG, "r", encoding="utf-8", errors="replace").read()
    lines = txt.splitlines()
    print("lines:", len(lines))
    cnt = collections.Counter(re.findall(r"unknown TypeClass: (\d+)", txt))
    print("spam counter:", cnt.most_common(6))
    idx = [i for i, l in enumerate(lines) if "unknown TypeClass" in l]
    if idx:
        print("first spam line", idx[0], "last", idx[-1])
        print("--- 18 lines before first spam ---")
        for l in lines[max(0, idx[0]-18):idx[0]]:
            print("  |", l[:180])
    print("--- last 25 non-spam lines ---")
    non = [l for l in lines if "unknown TypeClass" not in l]
    for l in non[-25:]:
        print("  >", l[:180])
except Exception as e:
    print("log fail:", e)

print("##### B) exe patch state #####")
data = open(EXE, "rb").read()
def off(v): return v - base
print("crash site 4F78C8:", data[off(0x4F78C8):off(0x4F78C8)+24].hex(" "))
for va, nm in ((0x2BBE75,"mutex"), (0x4F7951,"knife1"), (0x477A25,"knife3"), (0x7DF781,"cave")):
    print("%s @%X: %s" % (nm, va, data[off(va):off(va)+16].hex(" ")))
for nm in ("gamemd-spawn-ra2yrcpp.exe", "gamemd-spawn-ra2yrcpp.exe.orig-bak",
           "gamemd-spawn-ra2yrcpp.exe.bak2-precanbuild", "gamemd-spawn-ra2yrcpp.exe.bak3-preguard2"):
    try:
        b = open(os.path.join(GAI, nm), "rb").read()
        d = [i for i in range(min(len(b), len(data))) if b[i] != data[i]]
        rng = []
        for i in d:
            if rng and i <= rng[-1][1] + 24: rng[-1][1] = i
            else: rng.append([i, i])
        print("vs %s (%d bytes): %d diff %d ranges" % (nm, len(b), len(d), len(rng)))
        for a, bb in rng[:24]:
            print("    %06X-%06X new=%s old=%s" % (a, bb+1, data[a:bb+1].hex()[:64], b[a:bb+1].hex()[:64]))
    except Exception as e:
        print("vs %s -> %s" % (nm, e))

print("##### C) signals #####")
funcs = []
try:
    raw = open(SIG, encoding="utf-8").read()
    print("sig head:", raw[:220].replace("\n", " "))
    sig = json.loads(raw)
    def walk(x):
        if isinstance(x, list):
            for y in x: walk(y)
        elif isinstance(x, dict):
            a = n = None
            for k, v in x.items():
                lk = k.lower()
                if lk in ("address","addr","va","ea","start","start_ea","offset","rva","file_offset"): a = v
                if lk in ("name","sym","symbol","label","signature","func_name"): n = v
            if isinstance(a, str):
                try: a = int(a, 16) if a.lower().startswith("0x") else int(a)
                except Exception: a = None
            if isinstance(a, int) and isinstance(n, str): funcs.append((a, n))
            for k, v in x.items():
                if isinstance(v, str) and len(v) > 2:
                    try:
                        kk = int(k, 16) if k.lower().startswith("0x") else int(k)
                        funcs.append((kk, v))
                    except Exception: pass
            for v in x.values():
                if isinstance(v, (list, dict)): walk(v)
    walk(sig)
    s1 = set(funcs)
    f2 = sorted((a, n) for (a, n) in s1 if "::" in n and 0x400000 <= a <= 0xC00000)
    print("funcs total:", len(s1), "colons+range:", len(f2), f2[:2] if f2 else "")
    funcs = f2 if f2 else sorted(s1)
except Exception as e:
    print("signals fail:", e)

def find(a):
    if not funcs: return None
    i = bisect.bisect_right(funcs, (a,)) - 1
    return funcs[i] if i >= 0 else None

print("##### D) disasm #####")
if HAVE_CS:
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)
    def annot(a):
        f = find(a)
        return ("   ; %s+%X" % (f[1], a - f[0])) if f else ""
    def dis(va, n, label):
        print("--- %s ---" % label)
        for ins in md.disasm(data[off(va):off(va)+n], va):
            ex = ""
            if ins.mnemonic in ("call", "jmp") and re.fullmatch(r"0x[0-9a-f]+", ins.op_str):
                ex = annot(int(ins.op_str, 16))
            print("%08X  %-20s %s %s%s" % (ins.address, ins.bytes.hex(" "), ins.mnemonic, ins.op_str, ex))
    fa = find(0x4F78C8)
    print("sym 4F78C8:", fa)
    print("sym 4F7951:", find(0x4F7951), " sym 477A25:", find(0x477A25), " sym 7DF781:", find(0x7DF781))
    start = fa[0] if fa and 0 <= 0x4F78C8 - fa[0] <= 0x400 else 0x4F77C0
    dis(start, 0x4F78C8 - start + 0x60, "crash fn region")
    dis(0x4779E8, 0x78, "knife3 guard site")
    dis(0x7DF781, 0x50, "cave code")

print("##### E) frozen process memory #####")
pid = None
for p in psutil.process_iter(["name"]):
    if p.info["name"] == "gamemd-spawn-ra2yrcpp.exe":
        pid = p.pid
        try:
            mm = p.memory_maps()
            for addr, tag in ((0x6EF35300, "6EF35300"), (0x00E0CFE8, "stack"), (0x0E699D90, "EDI")):
                for m in mm:
                    try:
                        a0, a1 = (int(x, 16) for x in m.addr.split("-"))
                    except Exception:
                        continue
                    if a0 <= addr < a1:
                        print("%s -> %s %s" % (tag, m.path, m.addr))
                        break
        except Exception as e:
            print("maps fail:", e)
print("pid:", pid)
if pid:
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x0010 | 0x0400, False, pid)
    print("handle:", h)
    if h:
        def rd(addr, n):
            buf = ctypes.create_string_buffer(n)
            got = ctypes.c_size_t(0)
            ok = k32.ReadProcessMemory(h, ctypes.c_void_p(addr), buf, n, ctypes.byref(got))
            return buf.raw[:got.value] if ok else None
        for label, addr in (("EDI", 0x0E699D90), ("EBP", 0x0E694840)):
            raw = rd(addr, 0x700)
            if not raw or len(raw) < 0x660:
                print(label, "read fail", len(raw) if raw else raw)
                continue
            f634 = struct.unpack_from("<I", raw, 0x634)[0]
            vt0, it0, ct0, cp0 = struct.unpack_from("<IIII", raw, 0x638)
            vt1, it1, ct1, cp1 = struct.unpack_from("<IIII", raw, 0x654)
            print("%s@%08X f634=%08X OVR{vt=%08X it=%08X ct=%d cap=%d} PRE{vt=%08X it=%08X ct=%d cap=%d}" %
                  (label, addr, f634, vt0, it0, ct0, cp0, vt1, it1, ct1, cp1))
            strs = [s.decode("latin1") for s in re.findall(rb"[ -~]{4,}", raw[:0x400])]
            print("   strings:", strs[:16])
        v = rd(0x00E0CFE8 + 0x40, 4)
        if v:
            print("stack[esp+40]:", v.hex(), struct.unpack("<I", v)[0])
        k32.CloseHandle(h)
