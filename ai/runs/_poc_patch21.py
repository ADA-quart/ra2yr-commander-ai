"""v21 (P2): serve mode - external in-process restart via file sentinel.

RA2YRCPP_POC_SAVELOAD='serve' -> poc_mode 4:
  - poll 'restart_req' in the game working directory (~4/s);
  - on found: read nonce, delete req, run the restart sequence
    (clear 0xB81444 -> launch wrapper 0xB7BEE4 -> reset caches ->
     phase kick 0x69BAB0 -> phase-skip 600), then append
    '<nonce> ret=<r> took=<ms>' to 'restart_done'.
"""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

# 1) mode parsing: add "serve"
a1 = """        } else if (m == "start") {
          poc_mode = 3;
        }
"""
assert src.count(a1) == 1, "mode anchor"
src = src.replace(a1, """        } else if (m == "start") {
          poc_mode = 3;
        } else if (m == "serve") {
          poc_mode = 4;
        }
""")

# 2) keep the test save-game out of serve mode
a2 = "      if (poc_saves == 0U && poc_frames == 600U) {\n"
assert src.count(a2) == 1, "save anchor"
src = src.replace(
    a2, "      if (poc_mode != 4 && poc_saves == 0U && poc_frames == 600U) {\n")

# 3) serve branch, right after the v9 test block inside `if (poc_mode > 0)`
a3 = """        g_poc_in_load = false;
      }
    }
  }
  // ---- end poc ----
"""
assert src.count(a3) == 1, "tail anchor"
src = src.replace(a3, """        g_poc_in_load = false;
      }
      if (poc_mode == 4) {
        static u32 serve_tick = 0;
        if (++serve_tick >= 15U) {
          serve_tick = 0;
          FILE* rq = std::fopen("restart_req", "rb");
          if (rq != nullptr) {
            char nonce[128] = {0};
            std::fread(nonce, 1, sizeof(nonce) - 1, rq);
            std::fclose(rq);
            std::remove("restart_req");
            for (char* q = nonce; *q != '\\0'; ++q) {
              if (*q == '\\r' || *q == '\\n') {
                *q = '\\0';
                break;
              }
            }
            auto t0 = std::chrono::steady_clock::now();
            g_poc_in_load = true;
            *reinterpret_cast<int*>(0xB81444U) = 0;
            int r = reinterpret_cast<int(__cdecl*)()>(0xB7BEE4U)();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
            if (r == 1) {
              StateSave::get()->reset_for_new_scenario();
              reinterpret_cast<void(__fastcall*)(void*)>(0x69BAB0U)(
                  reinterpret_cast<void*>(0xA8B238U));
              g_poc_phase_skip = 600;
            }
            g_poc_in_load = false;
            plog("serve restart nonce=%s ret=%d took=%ldms skip=%d", nonce, r,
                 static_cast<long>(ms), g_poc_phase_skip);
            FILE* dn = std::fopen("restart_done", "a");
            if (dn != nullptr) {
              std::fprintf(dn, "%s ret=%d took=%ldms\\n", nonce, r,
                           static_cast<long>(ms));
              std::fflush(dn);
              std::fclose(dn);
            }
          }
        }
      }
    }
  }
  // ---- end poc ----
""")

SRC.write_text(src)
print("poc v21 applied (serve mode)")
