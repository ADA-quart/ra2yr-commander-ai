from pathlib import Path
SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()
a = "          g_poc_phase_skip = 6000;\n"
assert src.count(a) == 1
src = src.replace(a, "          g_poc_phase_skip = 1500;\n")
SRC.write_text(src)
print("poc v10b (skip=1500) applied")
