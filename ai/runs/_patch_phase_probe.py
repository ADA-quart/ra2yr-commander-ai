from pathlib import Path


ROOT = Path.home() / "ra2yrcpp" / "src"


def patch_fastcmd() -> None:
    path = ROOT / "fastcmd.hpp"
    text = path.read_text()
    if "FASTCMD_OP_POWER_PROBE" in text:
        return
    old = "  FASTCMD_OP_WARHEAD_BY_NAME = 5U,\n"
    new = (
        "  FASTCMD_OP_WARHEAD_BY_NAME = 5U,\n"
        "  FASTCMD_OP_POWER_PROBE = 6U,\n"
    )
    if old not in text:
        raise RuntimeError("fastcmd enum anchor not found")
    path.write_text(text.replace(old, new, 1))


def patch_hooks() -> None:
    path = ROOT / "hooks_yr.cpp"
    text = path.read_text()
    if "Read-only TechnoClass observability" in text:
        return
    old = "    w[10] = static_cast<u32>(O.current_mission());\n"
    new = """    w[10] = static_cast<u32>(O.current_mission());
    // Read-only TechnoClass observability for oracle phase/timing tests.
    // These live in the existing object-row padding, so the ABI size is
    // unchanged. Offsets are from the verified 1.001 binary layout.
    const auto self = O.pointer_self();
    if (self != 0U) {
      const auto* raw = reinterpret_cast<const u32*>(self);
      w[11] = raw[0x210U / 4U];  // currentBurstCount
      w[12] = raw[0x3b8U / 4U];  // currentBurstIndex (native FireWeapon)
      w[13] = raw[0x20cU / 4U];  // reloadTimer.TimeLeft
      w[14] = raw[0x310U / 4U];  // ammo
      w[15] = raw[0x13cU / 4U];  // currentWeaponSlot
    }
"""
    if old not in text:
        raise RuntimeError("hooks object-row anchor not found")
    path.write_text(text.replace(old, new, 1))


def patch_commands() -> None:
    path = ROOT / "commands_game.cpp"
    text = path.read_text()
    if "FASTCMD_OP_POWER_PROBE" in text:
        return
    if "#include <cstring>" not in text:
        old_include = "#include <cstdint>\n"
        if old_include not in text:
            raise RuntimeError("commands include anchor not found")
        text = text.replace(
            old_include, old_include + "#include <cstring>\n", 1)
    anchor = "      case fastbridge::FASTCMD_OP_PLACE_BUILDING: {\n"
    block = """      case fastbridge::FASTCMD_OP_POWER_PROBE: {
        // Read-only native power observability for the oracle harness.
        // GetPowerRatio is a pure accessor at 0x4FCE30; the HouseClass
        // accumulators are power_output/power_drain at +0x53a4/+0x53a8.
        const auto* house = ctx->current_player();
        if (house == nullptr || house->self() == 0U) {
          return 22;
        }
        using GetPowerRatioFn = double(__fastcall*)(void*);
        const auto fn = reinterpret_cast<GetPowerRatioFn>(0x4fce30U);
        const double ratio = fn(reinterpret_cast<void*>(house->self()));
        const auto* raw = reinterpret_cast<const u32*>(house->self());
        float ratio_f = static_cast<float>(ratio);
        std::memcpy(&cmd.reserved0, &ratio_f, sizeof(ratio_f));
        cmd.reserved1 = raw[0x53a4U / 4U];
        cmd.reserved2 = raw[0x53a8U / 4U];
        return 0;
      }

"""
    if anchor not in text:
        raise RuntimeError("commands switch anchor not found")
    path.write_text(text.replace(anchor, block + anchor, 1))


def main() -> None:
    patch_fastcmd()
    patch_hooks()
    patch_commands()
    print("patched phase/power probes")


if __name__ == "__main__":
    main()
