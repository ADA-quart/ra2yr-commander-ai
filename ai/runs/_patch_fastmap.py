from pathlib import Path


ROOT = Path("/home/tyts/ra2yrcpp")
HOOKS = ROOT / "src" / "hooks_yr.cpp"
ABI = ROOT / "src" / "ra2" / "abi.hpp"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(
            f"expected exactly one match, got {text.count(old)}:\n{old[:200]}")
    return text.replace(old, new, 1)


hooks = HOOKS.read_text()
hooks = replace_once(
    hooks,
    "//   14 request_ack, 15 reserved\n",
    "//   14 request_ack, 15 map_meta\n"
    "// map_meta: bits 0..9 width, bits 10..19 height, bits 20..31 map_seq\n",
)
hooks = replace_once(
    hooks,
    "static constexpr unsigned FB_SIZE = FB_HEADER + FB_MAX_HOUSES * FB_HOUSE +\n"
    "                                    FB_MAX_OBJECTS * FB_OBJECT +\n"
    "                                    FB_MAX_FACTORIES * FB_FACTORY +\n"
    "                                    FB_CMD_HEADER + FB_CMD_ENTRIES * FB_CMD_SLOT;\n",
    "static constexpr unsigned FB_BASE_SIZE =\n"
    "    FB_HEADER + FB_MAX_HOUSES * FB_HOUSE + FB_MAX_OBJECTS * FB_OBJECT +\n"
    "    FB_MAX_FACTORIES * FB_FACTORY + FB_CMD_HEADER +\n"
    "    FB_CMD_ENTRIES * FB_CMD_SLOT;\n"
    "static constexpr unsigned FB_MAP_MAX_W = 512U;\n"
    "static constexpr unsigned FB_MAP_MAX_H = 512U;\n"
    "static constexpr unsigned FB_MAP_CELL = 8U;\n"
    "static constexpr unsigned FB_MAP_OFFSET = FB_BASE_SIZE;\n"
    "static constexpr unsigned FB_MAP_SIZE =\n"
    "    FB_MAP_MAX_W * FB_MAP_MAX_H * FB_MAP_CELL;\n"
    "static constexpr unsigned FB_SIZE = FB_BASE_SIZE + FB_MAP_SIZE;\n",
)
hooks = replace_once(
    hooks,
    "static u32 g_fb_request_seen = 0;\nstatic int g_fastloop = -1;\n",
    "static u32 g_fb_request_seen = 0;\n"
    "static u32 g_fb_map_seq = 0;\n"
    "static unsigned g_fb_map_width = 0;\n"
    "static unsigned g_fb_map_height = 0;\n"
    "static int g_fastloop = -1;\n",
)

anchor = """// Publish control fields without copying the large state arrays.  This is
// used at a terminal event and at restart completion so Python can observe the
// edge while the game thread is still inside the restart call.
static void fastbridge_write_meta() {
"""

map_writer = """// Publish the engine-computed static cell description.  This is called only
// when map dimensions change (initial load or in-process scenario restart),
// never from the 63 Hz simulation path.  The record layout is:
//   0 passability, 1 QuickPassable, 2 LandType, 3 Height, 4 Level,
//   5 OverlayData, 6..7 OverlayTypeIndex (u16, 0xffff means unknown).
// The 512x512 table is row-major and lives after the command ring.
static void fastbridge_write_map(MapClass* M, ra2::abi::ABIGameMD* A) {
  if (g_fb_state < 0) {
    fastbridge_init();
  }
  if (g_fb_state != 1 || g_fb_view == nullptr || M == nullptr) {
    return;
  }
  const int width = static_cast<int>(M->MapCoordBounds.Right) + 1;
  const int height = static_cast<int>(M->MapCoordBounds.Bottom) + 1;
  if (width <= 0 || height <= 0 ||
      static_cast<unsigned>(width) > FB_MAP_MAX_W ||
      static_cast<unsigned>(height) > FB_MAP_MAX_H) {
    return;
  }

  auto* h = reinterpret_cast<u32*>(g_fb_view);
  auto* seq = h;
  *seq += 1U;  // odd = map table write in progress
  unsigned char* table = g_fb_view + FB_MAP_OFFSET;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      unsigned char* d =
          table + (static_cast<unsigned>(y) * FB_MAP_MAX_W +
                   static_cast<unsigned>(x)) * FB_MAP_CELL;
      CellStruct coords{static_cast<i16>(x), static_cast<i16>(y)};
      const CellClass* C = M->TryGetCellAt(coords);
      if (C == nullptr) {
        d[0] = 0xFFU;
        d[1] = 0xFFU;
        d[2] = 0xFFU;
        d[3] = 0U;
        d[4] = 0U;
        d[5] = 0U;
        d[6] = 0xFFU;
        d[7] = 0xFFU;
        continue;
      }
      bool quick = false;
      if (A != nullptr) {
        quick = ra2::abi::CellClass_QuickPassable::call(A, C);
      }
      d[0] = static_cast<unsigned char>(C->Passability);
      d[1] = quick ? 1U : 0U;
      d[2] = static_cast<unsigned char>(C->LandType);
      d[3] = static_cast<unsigned char>(C->Height);
      d[4] = static_cast<unsigned char>(C->Level);
      d[5] = static_cast<unsigned char>(C->OverlayData);
      const int overlay = static_cast<int>(C->OverlayTypeIndex);
      const unsigned overlay_u = overlay < 0
                                     ? 0xFFFFU
                                     : static_cast<unsigned>(overlay);
      d[6] = static_cast<unsigned char>(overlay_u & 0xFFU);
      d[7] = static_cast<unsigned char>((overlay_u >> 8U) & 0xFFU);
    }
  }
  g_fb_map_width = static_cast<unsigned>(width);
  g_fb_map_height = static_cast<unsigned>(height);
  g_fb_map_seq = (g_fb_map_seq + 1U) & 0xFFFU;
  h[15] = (g_fb_map_width & 0x3FFU) |
          ((g_fb_map_height & 0x3FFU) << 10U) |
          (g_fb_map_seq << 20U);
  *seq += 1U;  // even = map table stable
}

""" + anchor

hooks = replace_once(hooks, anchor, map_writer)

map_parse_block = """          ra2::parse_MapData(sval->mutable_map_data(), Mp, abi());
          poc_logline("[mapdata] frame=%u b=%d,%d,%d,%d",
                      static_cast<unsigned>(gbuf->current_frame()),
                      static_cast<int>(Mp->MapCoordBounds.Left),
                      static_cast<int>(Mp->MapCoordBounds.Top),
                      static_cast<int>(Mp->MapCoordBounds.Right),
                      static_cast<int>(Mp->MapCoordBounds.Bottom));
"""
hooks = replace_once(
    hooks,
    map_parse_block,
    map_parse_block +
    "          fastbridge_write_map(Mp, abi());\n",
)
HOOKS.write_text(hooks)

abi = ABI.read_text()
abi = replace_once(
    abi,
    "using CellClass_IsShrouded = Caller<0x487950, bool __cdecl (*)(CellClass*)>;\n",
    "using CellClass_IsShrouded = Caller<0x487950, bool __cdecl (*)(CellClass*)>;\n"
    "// 0x487950 is CellClass::QuickPassable; keep the historical name above\n"
    "// for ABI compatibility and add the explicit native spelling below.\n"
    "using CellClass_QuickPassable =\n"
    "    Caller<0x487950, bool __cdecl (*)(CellClass*)>;\n",
)
ABI.write_text(abi)
print("FASTMAP_PATCH_OK")
