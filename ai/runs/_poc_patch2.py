"""Upgrade the POC block in hooks_yr.cpp to v2 (file-logged, modes)."""
import re
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

pat = re.compile(
    re.escape("  // ---- poc: in-process save/load test (env-gated, no protocol) ----")
    + r".*?"
    + re.escape("  // ---- end poc ----\n"), re.S)
assert len(pat.findall(src)) == 1, "old poc block not found exactly once"

NEW = r"""  // ---- poc v2: save/load test (env-gated, file-logged) ----
  {
    static int poc_mode = -1;  // -1 unknown, 0 off, 1 save, 2 both
    if (poc_mode < 0) {
      const char* e = std::getenv("RA2YRCPP_POC_SAVELOAD");
      poc_mode = 0;
      if (e != nullptr) {
        std::string m(e);
        if (m == "save") {
          poc_mode = 1;
        } else if (m == "both") {
          poc_mode = 2;
        }
      }
    }
    if (poc_mode > 0) {
      static u32 poc_frames = 0;
      static u32 poc_saves = 0;
      static FILE* poc_out = nullptr;
      if (poc_out == nullptr) {
        poc_out = std::fopen(
            "C:\\Projects\\hsjj\\ai\\instances\\env127\\poc_result.txt", "a");
      }
      auto plog = [&](const char* fmt, auto... args) {
        if (poc_out == nullptr) {
          return;
        }
        char buf[512];
        int n = std::snprintf(buf, sizeof(buf), fmt, args...);
        if (n > 0) {
          long t = static_cast<long>(
              std::chrono::duration_cast<std::chrono::seconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count());
          std::fprintf(poc_out, "[%ld] %s\n", t, buf);
          std::fflush(poc_out);
        }
      };
      ++poc_frames;
      if (poc_frames == 30U) {
        HMODULE h = GetModuleHandleA("libra2yrcpp.dll");
        plog("init self=%p exe=%p ddraw=%p ipx=%p wsock=%p",
             reinterpret_cast<void*>(h),
             reinterpret_cast<void*>(GetModuleHandleA(nullptr)),
             reinterpret_cast<void*>(GetModuleHandleA("ddraw.dll")),
             reinterpret_cast<void*>(GetModuleHandleA("ipxwrapper.dll")),
             reinterpret_cast<void*>(GetModuleHandleA("wsock32.dll")));
      }
      if (poc_saves == 0U && poc_frames == 600U) {
        auto t0 = std::chrono::steady_clock::now();
        bool ok = reinterpret_cast<bool(__fastcall*)(
            const char*, const wchar_t*, bool)>(0x67CEF0)("poc_save.sav",
                                                          L"poc", false);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        plog("save ok=%d took=%ldms frame=%u", int(ok),
             static_cast<long>(ms), poc_frames);
        ++poc_saves;
      }
      if (poc_mode == 2 && poc_saves == 1U &&
          (poc_frames == 1200U || poc_frames == 1800U)) {
        plog("load about-to-call frame=%u", poc_frames);
        auto t0 = std::chrono::steady_clock::now();
        bool ok = reinterpret_cast<bool(__fastcall*)(const char*)>(0x67E440)(
            "poc_save.sav");
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::steady_clock::now() - t0).count();
        plog("load ok=%d took=%ldms frame=%u", int(ok),
             static_cast<long>(ms), poc_frames);
      }
    }
  }
  // ---- end poc ----
"""

src = pat.sub(lambda _m: NEW, src)
SRC.write_text(src)
print("poc v2 applied")
