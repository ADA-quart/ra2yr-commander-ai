"""v6: fix the broken mode-parse block from patch5."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()
bad = """        } else if (m == "both") {
          poc_mode = 2;
        }
        } else if (m == "start") {
          poc_mode = 3;
        }
"""
good = """        } else if (m == "both") {
          poc_mode = 2;
        } else if (m == "start") {
          poc_mode = 3;
        }
"""
assert src.count(bad) == 1, "broken block not found"
src = src.replace(bad, good)
SRC.write_text(src)
print("poc v6 (syntax fix) applied")
