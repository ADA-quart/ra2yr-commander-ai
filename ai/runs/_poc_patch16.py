"""v16: readiness-driven gating for map/cell parsing after restart.

- cut the post-restart cells-skip from 3000 to 60 ticks (the v15 run showed
  the stale-cache fix, not the skip, was what mattered);
- rebuild map_data when its dims no longer match current map bounds
  (self-heals when the new map becomes ready late);
- re-evaluate the valid-cell list when map bounds change, and keep
  parse_map's cached list in sync with the caller's previous-values buffer
  (refuse to parse on size mismatch instead of risking OOB);
- copy initial_state only once cells exist (non-empty snapshot).
"""
from pathlib import Path

SP = Path.home() / "ra2yrcpp" / "src" / "ra2" / "state_parser.cpp"
HK = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"

src = SP.read_text()
hk = HK.read_text()

# ---------- state_parser.cpp ----------

p1 = """  // Initialize valid cells
  if (g_valid_cell_objects.empty()) {
    g_valid_cell_objects = get_valid_cells(D);
  }

  auto* cellbuf = cell_buf.data();"""
assert src.count(p1) == 1, "pm refill anchor"
src = src.replace(p1, """  // Initialize valid cells; also refill if the caller's previous-values
  // buffer was re-sized (e.g. map bounds changed after a restart).
  if (g_valid_cell_objects.empty() ||
      g_valid_cell_objects.size() != previous->size()) {
    g_valid_cell_objects = get_valid_cells(D);
  }
  if (g_valid_cell_objects.size() != previous->size()) {
    return;  // map still changing; wait for a consistent pair
  }

  auto* cellbuf = cell_buf.data();""")

# ---------- hooks_yr.cpp ----------

h1 = "    g_poc_skip_cells = 3000U;\n"
assert hk.count(h1) == 1, "skip anchor"
hk = hk.replace(h1, "    g_poc_skip_cells = 60U;\n")

h2 = """    // Initialize MapData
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
"""
assert hk.count(h2) == 1, "mapdata anchor"
hk = hk.replace(h2, """    // Initialize MapData (rebuild when empty or when map dims changed)
    {
      auto* Mp = MapClass::Instance.get();
      const bool md_empty = sval->map_data().cells_size() == 0U;
      const bool md_bad_dims =
          Mp != nullptr &&
          (sval->map_data().width() !=
               static_cast<int>(Mp->MapCoordBounds.Right) + 1 ||
           sval->map_data().height() !=
               static_cast<int>(Mp->MapCoordBounds.Bottom) + 1);
      if (gbuf->current_frame() > 0U && (md_empty || md_bad_dims)) {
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
    }
""")

h3 = """    if (cells.empty() && gbuf->current_frame() > 0U) {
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
"""
assert hk.count(h3) == 1, "cells anchor"
hk = hk.replace(h3, """    {
      auto* Mc = MapClass::Instance.get();
      static int s_cell_bR = -2;
      static int s_cell_bB = -2;
      if (Mc != nullptr && gbuf->current_frame() > 0U) {
        const int bR = static_cast<int>(Mc->MapCoordBounds.Right);
        const int bB = static_cast<int>(Mc->MapCoordBounds.Bottom);
        if (cells.empty() || bR != s_cell_bR || bB != s_cell_bB) {
          auto valid_cells = ra2::get_valid_cells(Mc);
          static u32 s_last_n = 0xFFFFFFFFU;
          static u32 s_cells_logs = 0U;
          const auto n_cells = static_cast<u32>(valid_cells.size());
          if (n_cells != s_last_n || s_cells_logs < 2U) {
            s_last_n = n_cells;
            if (s_cells_logs < 60U) {
              ++s_cells_logs;
              poc_logline("[cells] #%u frame=%u n=%u bR=%d bB=%d",
                          s_cells_logs,
                          static_cast<unsigned>(gbuf->current_frame()),
                          n_cells, bR, bB);
            }
          }
          cells = std::vector<ra2::Cell>(valid_cells.size());
          s_cell_bR = bR;
          s_cell_bB = bB;
        }
      }
    }
""")

h4 = """    if (initial_state == nullptr) {
      initial_state = data()->sv.mutable_initial_game_state();
      initial_state->CopyFrom(*gbuf);
    }
"""
assert hk.count(h4) == 1, "initstate anchor"
hk = hk.replace(h4, """    if (initial_state == nullptr && !cells.empty()) {
      initial_state = data()->sv.mutable_initial_game_state();
      initial_state->CopyFrom(*gbuf);
    }
""")

SP.write_text(src)
HK.write_text(hk)
print("poc v16 applied")
