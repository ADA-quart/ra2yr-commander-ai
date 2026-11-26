import re
from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("b7ca38:"))
ret_re = re.compile(r"^\s+[0-9a-f]+:\s+(c3|c2 cb|cb|ca|[0-9a-f]{2} c3)\s")
entry = None
for j in range(idx, 0, -1):
    l = lines[j]
    if re.search(r":\s+(c3|cb|ca)\s*$", l) or re.search(r":\s+c2\s", l):
        entry = j + 1
        break
print("entry line:", lines[entry])
for l in lines[entry:entry + 34]:
    print(l)
addr = lines[entry].split(":")[0].strip()
print("=== callers of", addr, ":")
for l in lines:
    if re.search(r"call\s+" + addr + r"\b", l):
        print(l)
