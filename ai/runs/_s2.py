import re
from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
print("=== references to b7bfa5:")
for l in lines:
    if "b7bfa5" in l:
        print(l)
print("=== head of the function body (b7bfc1..):")
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("b7bfc1:"))
for l in lines[idx:idx + 80]:
    print(l)
