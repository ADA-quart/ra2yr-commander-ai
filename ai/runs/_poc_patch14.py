"""v13: gate map/cell parsing for 3000 ticks after a snapshot reload."""
from pathlib import Path
SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = "struct StateSave : public GameDataInterface {\n"
assert src.count(a1) == 1
src = src.replace(a1, "static u32 g_poc_skip_cells = 0;\n\n" + a1)

a2 = """  void reset_for_new_scenario() {
    cells.clear();
    initial_state = nullptr;
"""
assert src.count(a2) == 1
src = src.replace(a2, """  void reset_for_new_scenario() {
    g_poc_skip_cells = 3000U;
    cells.clear();
    initial_state = nullptr;
""")

a3 = """    // Initialize MapData
    if (gbuf->current_frame() > 0U && sval->map_data().cells_size() == 0U) {
"""
assert src.count(a3) == 1
src = src.replace(a3, """    if (g_poc_skip_cells > 0U) {
      --g_poc_skip_cells;
      return std::make_shared<ra2yrproto::ra2yr::GameState>(*gbuf);
    }

    // Initialize MapData
    if (gbuf->current_frame() > 0U && sval->map_data().cells_size() == 0U) {
""")

SRC.write_text(src)
print("poc v13 applied")
