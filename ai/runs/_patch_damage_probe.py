from pathlib import Path

fastcmd = Path("/home/tyts/ra2yrcpp/src/fastcmd.hpp")
commands = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
commands_hpp = Path("/home/tyts/ra2yrcpp/src/commands_game.hpp")


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"anchor count={text.count(old)}:\n{old}")
    return text.replace(old, new, 1)


text = fastcmd.read_text()
text = replace_once(
    text,
    "  FASTCMD_OP_PLACE_BUILDING = 3U,\n",
    "  FASTCMD_OP_PLACE_BUILDING = 3U,\n"
    "  FASTCMD_OP_TOTAL_DAMAGE_PROBE = 4U,\n",
)
text = replace_once(
    text,
    "int execute_fast_command(hooks_yr::GameCommandData* cb,\n"
    "                         const FastCommand& cmd);\n",
    "int execute_fast_command(hooks_yr::GameCommandData* cb,\n"
    "                         FastCommand& cmd);\n",
)
fastcmd.write_text(text)

text = commands.read_text()
text = replace_once(
    text,
    "int ra2yrcpp::commands_game::execute_fast_command(\n"
    "    ra2yrcpp::hooks_yr::GameCommandData* cb,\n"
    "    const ra2yrcpp::fastbridge::FastCommand& cmd) {\n",
    "int ra2yrcpp::commands_game::execute_fast_command(\n"
    "    ra2yrcpp::hooks_yr::GameCommandData* cb,\n"
    "    ra2yrcpp::fastbridge::FastCommand& cmd) {\n",
)
anchor = "      case fastbridge::FASTCMD_OP_PLACE_BUILDING: {\n"
branch = (
    "      case fastbridge::FASTCMD_OP_TOTAL_DAMAGE_PROBE: {\n"
    "        // Read-only oracle probe for MapClass::GetTotalDamage.  This is\n"
    "        // used only by the offline smoke harness; it does not mutate\n"
    "        // match state.\n"
    "        if (cmd.arg0 == 0U) {\n"
    "          return 22;\n"
    "        }\n"
    "        using GetTotalDamageFn =\n"
    "            int(__fastcall*)(int, WarheadTypeClass*, Armor, int);\n"
    "        const auto fn = reinterpret_cast<GetTotalDamageFn>(0x489180U);\n"
    "        cmd.reserved0 = static_cast<u32>(fn(\n"
    "            static_cast<int>(cmd.arg1),\n"
    "            reinterpret_cast<WarheadTypeClass*>(cmd.arg0),\n"
    "            static_cast<Armor>(cmd.rtti),\n"
    "            static_cast<int>(cmd.action)));\n"
    "        return 0;\n"
    "      }\n\n"
    + anchor
)
text = replace_once(text, anchor, branch)
commands.write_text(text)

text = commands_hpp.read_text()
text = replace_once(
    text,
    "int execute_fast_command(hooks_yr::GameCommandData* cb,\n"
    "                         const fastbridge::FastCommand& cmd);\n",
    "int execute_fast_command(hooks_yr::GameCommandData* cb,\n"
    "                         fastbridge::FastCommand& cmd);\n",
)
commands_hpp.write_text(text)
print("DAMAGE_PROBE_PATCH_OK")
