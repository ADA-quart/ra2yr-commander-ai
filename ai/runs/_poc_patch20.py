"""v20 (P1 final): phase-skip back to 600 (lowest tested value 300 passed,
but keep a 2x safety margin for unattended training)."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a = "          g_poc_phase_skip = 300;\n"
assert src.count(a) == 1, "phase skip anchor"
src = src.replace(a, "          g_poc_phase_skip = 600;\n")

SRC.write_text(src)
print("poc v20 applied (phase skip 600 = production)")
