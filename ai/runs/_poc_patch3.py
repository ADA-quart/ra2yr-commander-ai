"""Add a re-entrancy guard around the POC load (hooks_yr.cpp)."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

anchor1 = "DEFINE_HOOK(0x55de4f, GameLoopBegin, 0x7) {\n  (void)R;\n"
assert src.count(anchor1) == 1, "hook anchor not found"
guard = ("static bool g_poc_in_load = false;\n\n"
         "DEFINE_HOOK(0x55de4f, GameLoopBegin, 0x7) {\n"
         "  (void)R;\n"
         "  // POC: skip the whole hook while a snapshot load is in\n"
         "  // progress (LoadGame re-enters the main loop; parsing a\n"
         "  // half-loaded state and re-locking MainData crashed).\n"
         "  if (g_poc_in_load) {\n"
         "    return 0U;\n"
         "  }\n")
src = src.replace(anchor1, guard)

anchor2 = """        plog("load about-to-call frame=%u", poc_frames);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = reinterpret_cast<bool(__fastcall*)(const char*)>(0x67E440)(
            "poc_save.sav");
"""
assert src.count(anchor2) == 1, "load call anchor not found"
src = src.replace(anchor2, """        plog("load about-to-call frame=%u", poc_frames);
        auto t0 = std::chrono::steady_clock::now();
        g_poc_in_load = true;
        bool ok = reinterpret_cast<bool(__fastcall*)(const char*)>(0x67E440)(
            "poc_save.sav");
        g_poc_in_load = false;
""")

SRC.write_text(src)
print("poc v3 (re-entrancy guard) applied")
