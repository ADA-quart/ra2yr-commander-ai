"""v19 (P1c): shrink the post-restart phase-skip 600 -> 300 ticks."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a = "          g_poc_phase_skip = 600;\n"
assert src.count(a) == 1, "phase skip anchor"
src = src.replace(a, "          g_poc_phase_skip = 300;\n")

SRC.write_text(src)
print("poc v19 applied (phase skip 300)")
