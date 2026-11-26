"""Insert a gated save/load PoC into ra2yrcpp's GameLoopBegin hook.

Env-gated (RA2YRCPP_POC_SAVELOAD=1): at frame 600 saves the match to
poc_save.sav, at frames 1200/1800 loads it back, logging ok + wall-ms each
time.  No protocol changes - the point is to measure whether an in-process
snapshot round-trip works at all and how long it takes (vs 60-90 s for a
full process restart).
"""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

anchor = "  // Save state\n  StateSave::get()->execute();\n"
assert src.count(anchor) == 1, "anchor not found exactly once"

poc = """
  // ---- poc: in-process save/load test (env-gated, no protocol) ----
  if (std::getenv("RA2YRCPP_POC_SAVELOAD") != nullptr) {
    static u32 poc_frames = 0;
    static u32 poc_saves = 0;
    ++poc_frames;
    using save_game_t = bool(__fastcall*)(const char*, const wchar_t*, bool);
    using load_game_t = bool(__fastcall*)(const char*);
    if (poc_saves == 0U && poc_frames == 600U) {
      auto t0 = std::chrono::steady_clock::now();
      bool ok = reinterpret_cast<save_game_t>(0x67CEF0)("poc_save.sav",
                                                        L"poc", false);
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
      iprintf("POC save ok={} took={}ms frame={}", ok, ms, poc_frames);
      ++poc_saves;
    }
    if (poc_saves == 1U && (poc_frames == 1200U || poc_frames == 1800U)) {
      auto t0 = std::chrono::steady_clock::now();
      bool ok = reinterpret_cast<load_game_t>(0x67E440)("poc_save.sav");
      auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count();
      iprintf("POC load ok={} took={}ms frame={}", ok, ms, poc_frames);
    }
  }
  // ---- end poc ----
"""

src = src.replace(anchor, anchor + poc)
SRC.write_text(src)
print("poc patch applied")
