"""v4: reset per-scenario caches after a snapshot load + VEH backtrace."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = """    return std::make_unique<StateSave>(record_out);
  }
"""
assert src.count(a1) == 1, "StateSave::create anchor"
RESET_METHOD = r"""
  // POC: drop per-scenario caches after an in-process scenario reload
  // (stale cells/initial_state/map_data crashed the parser otherwise).
  void reset_for_new_scenario() {
    cells.clear();
    initial_state = nullptr;
    auto* sval = &data()->sv;
    sval->clear_map_data();
    sval->clear_initial_game_state();
    sval->clear_game_state();
  }
"""
src = src.replace(a1, a1 + RESET_METHOD)

a2 = "static bool g_poc_in_load = false;\n"
assert src.count(a2) == 1, "guard var anchor"
VEH = r"""static LONG WINAPI poc_veh(EXCEPTION_POINTERS* ep) {
  FILE* f = std::fopen(
      "C:\\Projects\\hsjj\\ai\\instances\\env127\\poc_result.txt",
      "a");
  if (f == nullptr) {
    return EXCEPTION_CONTINUE_SEARCH;
  }
  auto* rec = ep->ExceptionRecord;
  auto* ctx = ep->ContextRecord;
  std::fprintf(f, "[veh] code=%08lx eip=%08lx esp=%08lx\n",
               static_cast<unsigned long>(rec->ExceptionCode),
               static_cast<unsigned long>(ctx->Eip),
               static_cast<unsigned long>(ctx->Esp));
  HMODULE self = GetModuleHandleA("libra2yrcpp.dll");
  HMODULE exe = GetModuleHandleA(nullptr);
  auto su = reinterpret_cast<std::uintptr_t>(self);
  auto eu = reinterpret_cast<std::uintptr_t>(exe);
  auto* sp = reinterpret_cast<std::uintptr_t*>(ctx->Esp);
  for (int i = 0; i < 300; i++) {
    auto v = sp[i];
    if (v >= su && v < su + 0x400000U) {
      std::fprintf(f, "  [%d] self+%lx\n", i,
                   static_cast<unsigned long>(v - su));
    } else if (v >= eu && v < eu + 0x800000U) {
      std::fprintf(f, "  [%d] exe+%lx\n", i,
                   static_cast<unsigned long>(v - eu));
    }
  }
  std::fflush(f);
  std::fclose(f);
  return EXCEPTION_CONTINUE_SEARCH;
}

"""
src = src.replace(a2, VEH + a2)

a3 = "      if (poc_frames == 30U) {\n"
assert src.count(a3) == 1, "frame30 anchor"
VEHREG = r"""        static bool poc_veh_set = false;
        if (!poc_veh_set) {
          poc_veh_set = true;
          AddVectoredExceptionHandler(1, poc_veh);
        }
"""
src = src.replace(a3, a3 + VEHREG)

a4 = "        g_poc_in_load = false;\n"
assert src.count(a4) == 1, "load-return anchor"
RESETCALL = r"""        g_poc_in_load = false;
        if (ok) {
          StateSave::get()->reset_for_new_scenario();
          plog("caches reset after load");
        }
"""
src = src.replace(a4, RESETCALL)

SRC.write_text(src)
print("poc v4 applied")
