"""v15: drop stale cell-pointer cache on scenario restart; guard+probe map parse.

Root cause (from the v14 run): parse_map() caches valid CellClass* in a
function-local static. After an in-process scenario restart that cache
still points at the previous match's cells, so the first real cells parse
of the new match (frame ~4501, right when the 3000-tick skip expires)
reads freed memory -> crash/hang. Fix: hoist the cache to file scope and
clear it from StateSave::reset_for_new_scenario().
Also: guard against insane MapCoordBounds (unloaded map) instead of
looping forever, and log the first evaluations of the cells/mapdata path.
"""
from pathlib import Path

SP = Path.home() / "ra2yrcpp" / "src" / "ra2" / "state_parser.cpp"
SH = Path.home() / "ra2yrcpp" / "src" / "ra2" / "state_parser.hpp"
HK = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"

src = SP.read_text()
sh = SH.read_text()
hk = HK.read_text()

# ---------- state_parser.cpp ----------

a1 = "auto L = M->MapCoordBounds;\n  // Initialize valid cells"
assert src.count(a1) == 1, "gvc anchor"
src = src.replace(a1, """auto L = M->MapCoordBounds;
  // POC: refuse insane bounds (map not loaded yet) instead of hanging.
  if (L.Right > 4096 || L.Bottom > 4096) {
    return res;
  }
  // Initialize valid cells""")

a2 = """static constexpr int chunk = 128;
  static std::vector<CellClass*> valid_cell_objects;
  static std::array<Cell, chunk> cell_buf;"""
assert src.count(a2) == 1, "chunk anchor"
src = src.replace(a2, """static constexpr int chunk = 128;
  static std::array<Cell, chunk> cell_buf;""")

a3 = """  // Initialize valid cells
  if (valid_cell_objects.empty()) {
    valid_cell_objects = get_valid_cells(D);
  }

  auto* cellbuf = cell_buf.data();
  auto* cells = valid_cell_objects.data();"""
assert src.count(a3) == 1, "vco use1"
src = src.replace(a3, """  // Initialize valid cells
  if (g_valid_cell_objects.empty()) {
    g_valid_cell_objects = get_valid_cells(D);
  }

  auto* cellbuf = cell_buf.data();
  auto* cells = g_valid_cell_objects.data();""")

a4 = "const auto sz = static_cast<int>(valid_cell_objects.size());"
assert src.count(a4) == 1, "vco use2"
src = src.replace(
    a4, "const auto sz = static_cast<int>(g_valid_cell_objects.size());")

a5 = "// TODO(shmocz): objects\nvoid ra2::parse_map("
assert src.count(a5) == 1, "pm anchor"
src = src.replace(a5, """// POC: process-wide cell-pointer cache. Must be cleared after an
// in-process scenario restart (reset_map_cache); otherwise parse_map
// dereferences stale CellClass pointers from the previous match.
static std::vector<CellClass*> g_valid_cell_objects;

void ra2::reset_map_cache() { g_valid_cell_objects.clear(); }

// TODO(shmocz): objects
void ra2::parse_map(""")

# ---------- state_parser.hpp ----------

h1 = "std::vector<CellClass*> get_valid_cells(MapClass* M);\n"
assert sh.count(h1) == 1, "hpp anchor"
sh = sh.replace(
    h1,
    h1 + "\n// POC: drop cached CellClass* array after scenario restart.\n"
    "void reset_map_cache();\n")

# ---------- hooks_yr.cpp ----------

b0 = "#include <cstdarg>\n"
assert hk.count(b0) == 1, "cstdarg anchor"
hk = hk.replace(b0, b0 + "\nstatic void poc_logline(const char* fmt, ...);\n")

b1 = """  void reset_for_new_scenario() {
    g_poc_skip_cells = 3000U;
    cells.clear();
    initial_state = nullptr;
"""
assert hk.count(b1) == 1, "reset anchor"
hk = hk.replace(b1, """  void reset_for_new_scenario() {
    g_poc_skip_cells = 3000U;
    cells.clear();
    initial_state = nullptr;
    ra2::reset_map_cache();
""")

b2 = """    // Initialize MapData
    if (gbuf->current_frame() > 0U && sval->map_data().cells_size() == 0U) {
      ra2::parse_MapData(sval->mutable_map_data(), MapClass::Instance.get(),
                         abi());
    }
"""
assert hk.count(b2) == 1, "mapdata anchor"
hk = hk.replace(b2, """    // Initialize MapData
    if (gbuf->current_frame() > 0U && sval->map_data().cells_size() == 0U) {
      auto* Mp = MapClass::Instance.get();
      if (Mp != nullptr && Mp->MapCoordBounds.Right <= 4096 &&
          Mp->MapCoordBounds.Bottom <= 4096) {
        ra2::parse_MapData(sval->mutable_map_data(), Mp, abi());
        poc_logline("[mapdata] frame=%u b=%d,%d,%d,%d",
                    static_cast<unsigned>(gbuf->current_frame()),
                    static_cast<int>(Mp->MapCoordBounds.Left),
                    static_cast<int>(Mp->MapCoordBounds.Top),
                    static_cast<int>(Mp->MapCoordBounds.Right),
                    static_cast<int>(Mp->MapCoordBounds.Bottom));
      } else {
        static u32 md_defer = 0U;
        if ((md_defer++ % 600U) == 0U) {
          poc_logline("[mapdata] deferred frame=%u mp=%p",
                      static_cast<unsigned>(gbuf->current_frame()),
                      reinterpret_cast<void*>(Mp));
        }
      }
    }
""")

b3 = """    if (cells.empty() && gbuf->current_frame() > 0U) {
      auto valid_cells = ra2::get_valid_cells(MapClass::Instance.get());
      cells = std::vector<ra2::Cell>(valid_cells.size());
    }
"""
assert hk.count(b3) == 1, "cells anchor"
hk = hk.replace(b3, """    if (cells.empty() && gbuf->current_frame() > 0U) {
      auto valid_cells = ra2::get_valid_cells(MapClass::Instance.get());
      static u32 s_last_n = 0xFFFFFFFFU;
      static u32 s_cells_logs = 0U;
      const auto n_cells = static_cast<u32>(valid_cells.size());
      if (n_cells != s_last_n || s_cells_logs < 2U) {
        s_last_n = n_cells;
        if (s_cells_logs < 40U) {
          ++s_cells_logs;
          poc_logline("[cells] #%u frame=%u mp=%p n=%u", s_cells_logs,
                      static_cast<unsigned>(gbuf->current_frame()),
                      reinterpret_cast<void*>(MapClass::Instance.get()),
                      n_cells);
        }
      }
      cells = std::vector<ra2::Cell>(valid_cells.size());
    }
""")

SP.write_text(src)
SH.write_text(sh)
HK.write_text(hk)
print("poc v15 applied")
