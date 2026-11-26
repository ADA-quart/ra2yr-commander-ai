"""v5: add mode 'start' - call ScenarioClass::StartScenario in-process."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = """        } else if (m == "both") {
          poc_mode = 2;
        }
"""
assert src.count(a1) == 1, "mode parse anchor"
src = src.replace(a1, a1 + """        } else if (m == "start") {
          poc_mode = 3;
        }
""")

a2 = """        plog("load ok=%d took=%ldms frame=%u", int(ok),
             static_cast<long>(ms), poc_frames);
      }
"""
assert src.count(a2) == 1, "load block end anchor"
BLOCK = r"""      if (poc_mode == 3 && poc_saves == 1U && poc_frames == 1200U) {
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
src = src.replace(a2, a2 + BLOCK)

SRC.write_text(src)
print("poc v5 (start mode) applied")
