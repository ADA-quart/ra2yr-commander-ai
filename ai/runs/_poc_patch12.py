"""v11: post-resume probes inside the hook body (after the parser ran)."""
from pathlib import Path
SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()
a = """      if (poc_mode == 3 && poc_saves == 1U && poc_frames == 1200U) {
"""
assert src.count(a) == 1
POST = r"""      if (poc_mode == 3 && poc_saves == 1U &&
          (poc_frames == 1301U || poc_frames == 1401U ||
           poc_frames == 1501U || poc_frames == 1601U ||
           poc_frames == 1701U || poc_frames == 1801U ||
           poc_frames == 1901U || poc_frames == 2001U)) {
        plog("[hook] tick=%u engine_frame=%u mode=%ld", poc_frames,
             static_cast<unsigned>(Unsorted::CurrentFrame),
             static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)));
      }
"""
src = src.replace(a, POST + a)
SRC.write_text(src)
print("poc v11 applied")
