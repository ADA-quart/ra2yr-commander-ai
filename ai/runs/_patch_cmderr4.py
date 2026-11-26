from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
text = p.read_text()
text = text.replace("#include <cstdint>\n#include <cstdio>\n",
                    "#include <cstdint>\n", 1)
old = """    if (FILE* f = std::fopen("fastcmd_error.txt", "a"); f != nullptr) {
      std::fprintf(f, "op=%u action=%u object=%u: %s\\n",
                   cmd.op, cmd.action, cmd.arg0, e.what());
      std::fclose(f);
    }
    return 90;
"""
new = """    return 90;
"""
if text.count(old) != 1:
    raise SystemExit(f"anchor count={text.count(old)}")
p.write_text(text.replace(old, new, 1))
print("CMDERR4_PATCH_OK")
