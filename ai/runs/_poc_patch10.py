"""v10: suppress the state parser while a snapshot restart is in flight."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = "  if (g_poc_in_load) {\n    return 0U;\n  }\n"
assert src.count(a1) == 1, "guard anchor"
src = src.replace(a1, a1 + """  if (g_poc_phase_skip > 0) {
    --g_poc_phase_skip;
    if ((g_poc_phase_skip % 600) == 0) {
      FILE* f = std::fopen(
          "C:\\\\Projects\\\\hsjj\\\\ai\\\\instances\\\\env127\\\\poc_result.txt",
          "a");
      if (f != nullptr) {
        std::fprintf(f, "[skip] left=%d mode=%ld frame=%u kb=%d\\n",
                     g_poc_phase_skip,
                     static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)),
                     static_cast<unsigned>(Unsorted::CurrentFrame),
                     static_cast<int>(
                         *reinterpret_cast<unsigned char*>(0xA8E310U)));
        std::fflush(f);
        std::fclose(f);
      }
    }
    return 0U;
  }
""")

a2 = "static bool g_poc_in_load = false;\n"
assert src.count(a2) == 1
src = src.replace(a2, "static int g_poc_phase_skip = 0;\n" + a2)

a3 = """          plog("v9 phase-kick done took=%ldms mode=%ld", static_cast<long>(ms2),
               static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)));
        }
        g_poc_in_load = false;
"""
assert src.count(a3) == 1, "v9 kick tail anchor"
src = src.replace(a3, """          plog("v9 phase-kick done took=%ldms mode=%ld", static_cast<long>(ms2),
               static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)));
          g_poc_phase_skip = 6000;
          plog("v10 parser suppressed for %d ticks", g_poc_phase_skip);
        }
        g_poc_in_load = false;
""")

SRC.write_text(src)
print("poc v10 applied")
