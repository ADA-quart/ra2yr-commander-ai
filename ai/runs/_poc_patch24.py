"""v24 (fast-bridge Phase 1): per-tick binary state snapshot in shared memory.

Layout (all uint32, little endian), name 'ra2fast_<port>', size:
  header  32B : seq, frame, n_houses, n_objects, n_factories, stage, pad, pad
  houses  64B x 16  : self, money, power_out, power_drain, flags, pad,
                      faction[24 bytes], pad[12]
  objects 64B x 4096: self, type_ptr, house_ptr, x, y, health, flags,
                      dest_x, dest_y, array_index, mission, pad[5]
  factory 32B x 64  : owner, object, progress, flags, pad[4]

flags: house: 1 defeated, 2 current_player, 4 is_winner, 8 is_human
       object: 1 on_map, 2 deployed, 4 in_limbo, 8 selected
       factory: 1 on_hold, 2 completed
Enabled only when the game process env has RA2YRCPP_FASTBRIDGE=1.
"""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

# 1) include <cstring> for memset/strncpy
a1 = "#include <cstdarg>\n"
assert src.count(a1) == 1, "cstdarg anchor"
src = src.replace(a1, a1 + "#include <cstring>\n")

# 2) snapshot writer, placed right before StateSave (after poc_mode decl)
a2 = "\nstatic int poc_mode = -1;  // POC env mode; >0 enables diagnostics\n"
assert src.count(a2) == 1, "poc_mode anchor"
WRITER = r"""
// ---- fast-bridge Phase 1: binary state snapshot in shared memory ----
static constexpr unsigned FB_HEADER = 32U;
static constexpr unsigned FB_HOUSE = 64U;
static constexpr unsigned FB_OBJECT = 64U;
static constexpr unsigned FB_FACTORY = 32U;
static constexpr unsigned FB_MAX_HOUSES = 16U;
static constexpr unsigned FB_MAX_OBJECTS = 4096U;
static constexpr unsigned FB_MAX_FACTORIES = 64U;
static constexpr unsigned FB_SIZE = FB_HEADER + FB_MAX_HOUSES * FB_HOUSE +
                                    FB_MAX_OBJECTS * FB_OBJECT +
                                    FB_MAX_FACTORIES * FB_FACTORY;
static int g_fb_state = -1;  // -1 uninit, 0 off, 1 on
static unsigned char* g_fb_view = nullptr;

static void fastbridge_init() {
  g_fb_state = 0;
  const char* e = std::getenv("RA2YRCPP_FASTBRIDGE");
  if (e == nullptr || e[0] != '1') {
    return;
  }
  unsigned port = ra2yrcpp::Main::get()->config().c().port;
  char name[64];
  std::snprintf(name, sizeof(name), "ra2fast_%u", port);
  HANDLE h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                0, static_cast<DWORD>(FB_SIZE), name);
  if (h == nullptr) {
    return;
  }
  void* v = MapViewOfFile(h, FILE_MAP_WRITE, 0, 0, FB_SIZE);
  if (v == nullptr) {
    return;
  }
  g_fb_view = static_cast<unsigned char*>(v);
  std::memset(g_fb_view, 0, FB_SIZE);
  g_fb_state = 1;
}

static void fastbridge_write(const ra2yrproto::ra2yr::GameState& G) {
  if (g_fb_state < 0) {
    fastbridge_init();
  }
  if (g_fb_state != 1 || g_fb_view == nullptr) {
    return;
  }
  unsigned char* base = g_fb_view;
  auto* seq = reinterpret_cast<u32*>(base);
  *seq += 1U;  // odd = write in progress
  auto* h = reinterpret_cast<u32*>(base);
  unsigned nh = G.houses_size() < static_cast<int>(FB_MAX_HOUSES)
                    ? static_cast<unsigned>(G.houses_size())
                    : FB_MAX_HOUSES;
  unsigned no = G.objects_size() < static_cast<int>(FB_MAX_OBJECTS)
                    ? static_cast<unsigned>(G.objects_size())
                    : FB_MAX_OBJECTS;
  unsigned nf = G.factories_size() < static_cast<int>(FB_MAX_FACTORIES)
                    ? static_cast<unsigned>(G.factories_size())
                    : FB_MAX_FACTORIES;
  h[1] = G.current_frame();
  h[2] = nh;
  h[3] = no;
  h[4] = nf;
  h[5] = static_cast<u32>(G.stage());
  unsigned char* hp = base + FB_HEADER;
  for (unsigned i = 0; i < nh; ++i) {
    const auto& H = G.houses(static_cast<int>(i));
    auto* w = reinterpret_cast<u32*>(hp + i * FB_HOUSE);
    w[0] = H.self();
    w[1] = static_cast<u32>(H.money());
    w[2] = static_cast<u32>(H.power_output());
    w[3] = static_cast<u32>(H.power_drain());
    w[4] = (H.defeated() ? 1U : 0U) | (H.current_player() ? 2U : 0U) |
           (H.is_winner() ? 4U : 0U) | (H.is_human_player() ? 8U : 0U);
    w[5] = 0U;
    char* fac = reinterpret_cast<char*>(hp + i * FB_HOUSE + 24U);
    std::strncpy(fac, H.faction().c_str(), 23);
    fac[23] = '\0';
  }
  unsigned char* op = hp + FB_MAX_HOUSES * FB_HOUSE;
  for (unsigned i = 0; i < no; ++i) {
    const auto& O = G.objects(static_cast<int>(i));
    auto* w = reinterpret_cast<u32*>(op + i * FB_OBJECT);
    w[0] = O.pointer_self();
    w[1] = O.pointer_technotypeclass();
    w[2] = O.pointer_house();
    w[3] = static_cast<u32>(O.coordinates().x());
    w[4] = static_cast<u32>(O.coordinates().y());
    w[5] = static_cast<u32>(O.health());
    w[6] = (O.on_map() ? 1U : 0U) | (O.deployed() ? 2U : 0U) |
           (O.in_limbo() ? 4U : 0U) | (O.selected() ? 8U : 0U);
    w[7] = static_cast<u32>(O.destination().x());
    w[8] = static_cast<u32>(O.destination().y());
    w[9] = O.array_index();
    w[10] = static_cast<u32>(O.current_mission());
  }
  unsigned char* fp = op + FB_MAX_OBJECTS * FB_OBJECT;
  for (unsigned i = 0; i < nf; ++i) {
    const auto& F = G.factories(static_cast<int>(i));
    auto* w = reinterpret_cast<u32*>(fp + i * FB_FACTORY);
    w[0] = F.owner();
    w[1] = F.object();
    w[2] = static_cast<u32>(F.progress_timer());
    w[3] = (F.on_hold() ? 1U : 0U) | (F.completed() ? 2U : 0U);
  }
  *seq += 1U;  // even = stable
}
// ---- end fast-bridge ----
"""
src = src.replace(a2, WRITER + a2)

# 3) call site inside state_to_protobuf (after houses/objects/factories parse)
a3 = "    ra2::parse_Factories(gbuf->mutable_factories());\n"
assert src.count(a3) == 1, "factories anchor"
src = src.replace(a3, a3 + "    fastbridge_write(*gbuf);\n")

SRC.write_text(src)
print("poc v24 applied (fastbridge snapshot)")
