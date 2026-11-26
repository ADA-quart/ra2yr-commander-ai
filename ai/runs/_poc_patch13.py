"""v12: probe ladder to find where the game-loop stalls after resume."""
from pathlib import Path
SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = "#include <cstdio>\n"
assert src.count(a1) == 1
src = src.replace(a1, a1 + "#include <cstdarg>\n")

a2 = "static int g_poc_phase_skip = 0;\n"
assert src.count(a2) == 1
HELP = r"""static void poc_logline(const char* fmt, ...) {
  FILE* f = std::fopen(
      "C:\\Projects\\hsjj\\ai\\instances\\env127\\poc_result.txt", "a");
  if (f == nullptr) {
    return;
  }
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(f, fmt, ap);
  va_end(ap);
  std::fputc('\n', f);
  std::fflush(f);
  std::fclose(f);
}
static u32 g_poc_enter = 0;
static u32 g_poc_body = 0;
"""
src = src.replace(a2, HELP + a2)

a3 = "DEFINE_HOOK(0x55de4f, GameLoopBegin, 0x7) {\n  (void)R;\n"
assert src.count(a3) == 1
src = src.replace(a3, a3 + """  ++g_poc_enter;
  if ((g_poc_enter % 300U) == 0U) {
    poc_logline("[enter] n=%u mode=%ld frame=%u", g_poc_enter,
                static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)),
                static_cast<unsigned>(Unsorted::CurrentFrame));
  }
""")

a4 = "  auto [mut, M] = MainData::acquire();\n\n  // Save state\n  StateSave::get()->execute();\n"
assert src.count(a4) == 1, "acquire anchor"
src = src.replace(a4, """  ++g_poc_body;
  if ((g_poc_body % 300U) == 0U) {
    poc_logline("[body] n=%u", g_poc_body);
  }
  auto [mut, M] = MainData::acquire();
  if ((g_poc_body % 300U) == 0U) {
    poc_logline("[acq] n=%u", g_poc_body);
  }

  // Save state
  StateSave::get()->execute();
  if ((g_poc_body % 300U) == 0U) {
    poc_logline("[postparse] n=%u frame=%u", g_poc_body,
                static_cast<unsigned>(Unsorted::CurrentFrame));
  }
""")

a5 = "  GameCommandData::get()->consume_work();\n"
assert src.count(a5) == 1
src = src.replace(a5, a5 + """  if ((g_poc_body % 300U) == 0U) {
    poc_logline("[work] n=%u frame=%u", g_poc_body,
                static_cast<unsigned>(Unsorted::CurrentFrame));
  }
""")

SRC.write_text(src)
print("poc v12 (probe ladder) applied")
