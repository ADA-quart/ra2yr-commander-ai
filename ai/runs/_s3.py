import re
from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
print("=== all refs to 0xb81444:")
for l in lines:
    if "b81444" in l:
        print(l)
print("=== caller context around b7beea:")
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("b7beea:"))
for l in lines[idx - 45:idx + 8]:
    print(l)
