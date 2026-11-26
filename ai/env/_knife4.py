import os, shutil, sys

EXE = r"C:\Projects\hsjj\ai\instances\env0\gamemd-spawn-ra2yrcpp.exe"
BAK = r"C:\Projects\hsjj\ai\game_ai1\gamemd-spawn-ra2yrcpp.exe.bak4-preallocfix"
ALT = [r"C:\Projects\hsjj\ai\game_ai1\gamemd-spawn-ra2yrcpp.exe",
       r"C:\Projects\hsjj\ai\instances\env1\gamemd-spawn-ra2yrcpp.exe",
       r"C:\Projects\hsjj\ai\instances\env2\gamemd-spawn-ra2yrcpp.exe",
       r"C:\Projects\hsjj\ai\instances\env3\gamemd-spawn-ra2yrcpp.exe"]

base = 0x400000
data = bytearray(open(EXE, "rb").read())
def off(v):
    return v - base

exp = {
    0x477A23: "7429",
    0x477A2A: "cccccccccccccc",
    0x7DF7A6: "e9a382c9ff",
    0x7DF7AB: "cc" * 16,
}
bad = False
for va, h in exp.items():
    cur = bytes(data[off(va):off(va)+len(bytes.fromhex(h))]).hex()
    if cur != h:
        print("MISMATCH @%X have=%s want=%s" % (va, cur, h))
        bad = True
if bad:
    sys.exit("pre-check failed")

md = None
try:
    import capstone
    md = capstone.Cs(capstone.CS_ARCH_X86, capstone.CS_MODE_32)
    print("--- pre: tail 0x477A46..0x477A78 ---")
    for ins in md.disasm(bytes(data[off(0x477A46):off(0x477A46)+0x32]), 0x477A46):
        print("%08X  %-20s %s %s" % (ins.address, ins.bytes.hex(" "), ins.mnemonic, ins.op_str))
except Exception as e:
    print("capstone missing:", e)

if not os.path.exists(BAK):
    shutil.copy2(EXE, BAK)
    print("backup ->", BAK)
else:
    print("backup exists")

data[off(0x477A23):off(0x477A23)+2] = bytes.fromhex("7405")
data[off(0x477A2A):off(0x477A2A)+5] = bytes.fromhex("e97c7d3600")
data[off(0x7DF7A6):off(0x7DF7A6)+5] = bytes.fromhex("e900000000")
cave = bytes.fromhex("31c0894608894610894614e99f82c9ff")
data[off(0x7DF7AB):off(0x7DF7AB)+len(cave)] = cave

open(EXE, "wb").write(bytes(data))
print("patched", EXE)

chk = open(EXE, "rb").read()
print("verify @477A23:", chk[off(0x477A23):off(0x477A23)+2].hex())
print("verify @477A2A:", chk[off(0x477A2A):off(0x477A2A)+7].hex())
print("verify @7DF7A6:", chk[off(0x7DF7A6):off(0x7DF7A6)+5].hex())
print("verify @7DF7AB:", chk[off(0x7DF7AB):off(0x7DF7AB)+16].hex())
if md is not None:
    print("--- post: cave4 ---")
    for ins in md.disasm(bytes(chk[off(0x7DF7AB):off(0x7DF7AB)+0x10]), 0x7DF7AB):
        print("%08X  %-20s %s %s" % (ins.address, ins.bytes.hex(" "), ins.mnemonic, ins.op_str))
    print("--- post: 0x477A20..0x477A32 ---")
    for ins in md.disasm(bytes(chk[off(0x477A20):off(0x477A20)+0x12]), 0x477A20):
        print("%08X  %-20s %s %s" % (ins.address, ins.bytes.hex(" "), ins.mnemonic, ins.op_str))

for p in ALT:
    try:
        b = open(p, "rb").read()
        ok = b[off(0x477A23):off(0x477A23)+2].hex() == "7405"
        print("%s -> patched=%s" % (p, ok))
    except FileNotFoundError:
        print(p, "missing")
