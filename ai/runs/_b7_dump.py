from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("b7ca38:"))
for l in lines[max(0, idx - 100):idx + 120]:
    print(l)
