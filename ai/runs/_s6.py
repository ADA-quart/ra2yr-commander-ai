from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
print("=== refs to 48cd91:")
for l in lines:
    if "48cd91" in l:
        print(l)
idx1 = next(i for i, l in enumerate(lines) if l.strip().startswith("48cde5:"))
print("=== post-launch block 48cde5..48cf4c:")
for l in lines[idx1:idx1 + 90]:
    print(l)
