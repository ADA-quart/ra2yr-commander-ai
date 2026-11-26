from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
text = p.read_text()
if '#include <cstdio>' not in text:
    text = text.replace(
        '#include <cstdint>\n',
        '#include <cstdint>\n#include <cstdio>\n',
        1,
    )
old = """    if (what.find("invalid cell") != std::string::npos) {
      return 93;
    }
    dprintf("fastcmd error op={} action={} object={}: {}",
            cmd.op, cmd.action, cmd.arg0, e.what());
    return 90;
"""
new = """    if (what.find("invalid cell") != std::string::npos) {
      return 93;
    }
    if (FILE* f = std::fopen("fastcmd_error.txt", "a"); f != nullptr) {
      std::fprintf(f, "op=%u action=%u object=%u: %s\\n",
                   cmd.op, cmd.action, cmd.arg0, e.what());
      std::fclose(f);
    }
    return 90;
"""
if text.count(old) != 1:
    raise SystemExit(f"anchor count={text.count(old)}")
p.write_text(text.replace(old, new, 1))
print("CMDERR3_PATCH_OK")
