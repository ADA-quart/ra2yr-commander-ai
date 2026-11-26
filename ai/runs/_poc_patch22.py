"""v22 (P3 prep): gate POC diagnostics on poc_mode>0; relative log paths.

- all five diagnostic writers switch from the hardcoded
  instances\\env127\\poc_result.txt to a relative "poc_result.txt"
  (per-instance, cwd = instance dir);
- poc_mode moves to file scope; poc_logline returns early unless a POC
  mode is active, so plain farm instances write nothing;
- the [scn] StartScenario trace is gated too.
"""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

# 1) absolute env127 path -> relative
ABS = r'"C:\\Projects\\hsjj\\ai\\instances\\env127\\poc_result.txt"'
n = src.count(ABS)
assert n == 5, "abs path count %d" % n
src = src.replace(ABS, '"poc_result.txt"')

# 2) file-scope poc_mode (before the forward declaration)
a2 = "\nstatic void poc_logline(const char* fmt, ...);\n"
assert src.count(a2) == 1, "fwd decl anchor"
src = src.replace(
    a2,
    "\nstatic int poc_mode = -1;  // POC env mode; >0 enables diagnostics\n"
    "static void poc_logline(const char* fmt, ...);\n")

# 3) drop the block-local declaration
a3 = "    static int poc_mode = -1;  // -1 unknown, 0 off, 1 save, 2 both\n"
assert src.count(a3) == 1, "local decl anchor"
src = src.replace(
    a3, "    // poc_mode is at file scope so diagnostics can be gated\n")

# 4) gate poc_logline
a4 = "static void poc_logline(const char* fmt, ...) {\n"
assert src.count(a4) == 1, "poc_logline def anchor"
src = src.replace(
    a4, "static void poc_logline(const char* fmt, ...) {\n"
        "  if (poc_mode <= 0) {\n    return;\n  }\n")

# 5) gate the [scn] trace
a5 = ('  FILE* f = std::fopen(\n'
      '      "poc_result.txt", "a");\n'
      "  if (f != nullptr) {\n")
assert src.count(a5) == 1, "scn block anchor"
src = src.replace(
    a5,
    "  FILE* f = nullptr;\n"
    "  if (poc_mode > 0) {\n"
    '    f = std::fopen("poc_result.txt", "a");\n'
    "  }\n"
    "  if (f != nullptr) {\n")

SRC.write_text(src)
print("poc v22 applied (log gating + relative paths)")
