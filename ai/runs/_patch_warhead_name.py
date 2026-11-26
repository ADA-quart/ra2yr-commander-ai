from pathlib import Path

fastcmd = Path("/home/tyts/ra2yrcpp/src/fastcmd.hpp")
commands = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)}:\n{old}")
    return text.replace(old, new, 1)


text = fastcmd.read_text()
text = replace_once(
    text,
    "  FASTCMD_OP_TOTAL_DAMAGE_PROBE = 4U,\n",
    "  FASTCMD_OP_TOTAL_DAMAGE_PROBE = 4U,\n"
    "  FASTCMD_OP_WARHEAD_BY_NAME = 5U,\n",
)
fastcmd.write_text(text)

text = commands.read_text()
anchor = "      case fastbridge::FASTCMD_OP_TOTAL_DAMAGE_PROBE: {\n"
branch = (
    "      case fastbridge::FASTCMD_OP_WARHEAD_BY_NAME: {\n"
    "        char name[5] = {0, 0, 0, 0, 0};\n"
    "        const u32 packed = static_cast<u32>(cmd.arg0);\n"
    "        name[0] = static_cast<char>(packed & 0xFFU);\n"
    "        name[1] = static_cast<char>((packed >> 8U) & 0xFFU);\n"
    "        name[2] = static_cast<char>((packed >> 16U) & 0xFFU);\n"
    "        name[3] = static_cast<char>((packed >> 24U) & 0xFFU);\n"
    "        const auto* wh = WarheadTypeClass::Find(name);\n"
    "        cmd.reserved0 = reinterpret_cast<u32>(wh);\n"
    "        return wh == nullptr ? 31 : 0;\n"
    "      }\n\n"
    + anchor
)
text = replace_once(text, anchor, branch)
commands.write_text(text)
print("WARHEAD_NAME_PATCH_OK")
