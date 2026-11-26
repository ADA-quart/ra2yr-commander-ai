"""v8: restart via the engine's full launch wrapper (0xB7BEE4)."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = """      if (poc_mode == 3 && poc_saves == 1U && poc_frames == 1200U) {
        plog("start-scenario about-to-call frame=%u", poc_frames);
        auto t0 = std::chrono::steady_clock::now();
        g_poc_in_load = true;
        bool ok2 = reinterpret_cast<bool(__fastcall*)(const char*, bool, int)>(
            0x683AB0)("spawnmap.ini", false, -1);
        g_poc_in_load = false;
        auto ms2 = std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - t0).count();
        plog("start-scenario ok=%d took=%ldms frame=%u", int(ok2),
             static_cast<long>(ms2), poc_frames);
        if (ok2) {
          StateSave::get()->reset_for_new_scenario();
          plog("caches reset after start-scenario");
        }
      }
"""
assert src.count(a1) == 1, "v5 start block not found"
BLOCK = r"""      if (poc_mode == 3 && poc_saves == 1U && poc_frames == 1200U) {
        plog("launch-fn pre mode=%ld f44=%ld f7e0=%ld f338=%ld",
             static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)),
             static_cast<long>(*reinterpret_cast<int*>(0xB81444U)),
             static_cast<long>(*reinterpret_cast<int*>(0xB817E0U)),
             static_cast<long>(*reinterpret_cast<unsigned char*>(0xB81338U)));
        auto t0 = std::chrono::steady_clock::now();
        g_poc_in_load = true;
        *reinterpret_cast<int*>(0xB81444U) = 0;
        int r = reinterpret_cast<int(__cdecl*)()>(0xB7BEE4U)();
        g_poc_in_load = false;
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        plog("launch-fn ret=%d took=%ldms mode=%ld f44=%ld", r,
             static_cast<long>(ms),
             static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)),
             static_cast<long>(*reinterpret_cast<int*>(0xB81444U)));
        if (r == 1) {
          StateSave::get()->reset_for_new_scenario();
          plog("caches reset after launch-fn");
        }
      }
"""
src = src.replace(a1, BLOCK)
SRC.write_text(src)
print("poc v8 (launch wrapper) applied")
