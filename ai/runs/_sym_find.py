"""Locate the function containing crash offset 0x14EB2/0x14F62 in the dll."""
import subprocess

DLL = "libra2yrcpp.dll"
NM = "i686-w64-mingw32-nm"
OD = "i686-w64-mingw32-objdump"

out = subprocess.run([NM, "-C", "-n", "--defined-only", DLL],
                     capture_output=True, text=True).stdout
syms = []
for ln in out.splitlines():
    parts = ln.split()
    if len(parts) >= 3:
        try:
            addr = int(parts[0], 16)
        except ValueError:
            continue
        syms.append((addr, " ".join(parts[2:])))
syms.sort()
print("nm symbols:", len(syms))

# .text VMA = 0x70BC1000, first section RVA 0x1000 ->
# crash (runtime base 0x6EF20000 + 0x14F62) maps to VMA 0x70BC1000+0x13F62.
for target in (0x70BC1000 + 0x13F62, 0x70BC1000 + 0x13EB2,
               0x70BC1000 + 0x14F62):
    below = [s for s in syms if s[0] <= target]
    if below:
        a, n = below[-1]
        print("target %#x -> nearest below: %#x (+%#x) %s"
              % (target, a, target - a, n[:110]))
    else:
        print("target %#x -> no symbol below" % target)

if not syms:
    for lo, hi in ((0x15E00, 0x16100), (0x14E00, 0x15100)):
        print("=== disasm %#x..%#x" % (lo, hi))
        d = subprocess.run([OD, "-d", "--start-address=%#x" % lo,
                            "--stop-address=%#x" % hi, DLL],
                           capture_output=True, text=True).stdout
        print("\n".join(d.splitlines()[:70]))
