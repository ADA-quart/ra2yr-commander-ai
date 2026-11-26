import re
from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("69bab0:"))
print("=== 0x69bab0 head:")
for l in lines[idx:idx + 40]:
    print(l)
print("=== exe frame 0xfd927 context:")
idx2 = next((i for i, l in enumerate(lines) if l.strip().startswith("fd927:")), None)
if idx2:
    for l in lines[max(0, idx2 - 25):idx2 + 8]:
        print(l)
