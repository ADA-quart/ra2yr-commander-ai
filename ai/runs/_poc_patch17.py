"""v17 (P1a): shrink the post-restart phase-skip 1500 -> 900 ticks."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a = "          g_poc_phase_skip = 1500;\n"
assert src.count(a) == 1, "phase skip anchor"
src = src.replace(a, "          g_poc_phase_skip = 900;\n")

SRC.write_text(src)
print("poc v17 applied (phase skip 900)")
