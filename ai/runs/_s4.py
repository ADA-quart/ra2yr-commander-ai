from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
for target, label in (("b7bee4", "wrapper"), ("b7be55", "assign-houses fn")):
    print("=== refs to", target, "(" + label + "):")
    for l in lines:
        if target in l and "call" in l:
            print(l)
print("=== caller-context of b7bee4 (40 before):")
idx = next(i for i, l in enumerate(lines) if l.strip().startswith("b7bee4:"))
for l in lines[idx - 50:idx + 6]:
    print(l)
