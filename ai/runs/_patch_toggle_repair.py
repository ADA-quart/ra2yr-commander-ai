"""Press the sidebar wrench by toggling BuildingClass::IsBeingRepaired directly.

r45: every REPAIR press returned ``state=2 code=0`` while HP, cash and the
wrench state stayed flat.  The fast path recorded NETWORK_EVENT_Repair through
``ClickEvent``; the engine accepts the event but the building's repair flag is
flipped by ``BuildingClass::ToggleRepairMode`` (0x446FF0, body is
``IsBeingRepaired = !IsBeingRepaired``), which is what the sidebar button calls.

This patch replaces the event with that native call.  Because it toggles, it
reads the live flag first and only calls when the requested state differs, so a
retry can never switch an active repair off.  arg1 bit 1 means "off", matching
the adapter's convention.
"""
from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
backup = p.with_suffix(".cpp.bak_toggle")
if not backup.exists():
    backup.write_text(p.read_text())
text = p.read_text()

anchor = """namespace r2p = ra2yrproto::ra2yr;
"""
add = """namespace r2p = ra2yrproto::ra2yr;

namespace {

// Body: IsBeingRepaired = !IsBeingRepaired.  Default Caller codegen is
// __thiscall, so the single pointer argument lands in ECX.
using BuildingClassToggleRepairMode =
    ra2::abi::Caller<0x446FF0U, void __cdecl (*)(std::uintptr_t)>;

}  // namespace
"""

old_block = """          // YRpp compiles WhatAmI/CanBeRepaired/SetRepairState down to stubs
          // (RT/R0/RX), so classify through the vtable wrapper and press the
          // wrench with the same network event a player click produces.
          if (ra2::abi::AbstractClass_WhatAmI::call(
                  cb->abi(), reinterpret_cast<AbstractClass*>(
                                  static_cast<std::uintptr_t>(cmd.arg0))) !=
              AbstractType::Building) {
            return 29;
          }
          if (!cb->abi()->ClickEvent(
                  static_cast<u32>(cmd.arg0),
                  static_cast<u8>(r2p::NETWORK_EVENT_Repair))) {
            return 32;
          }
          dprintf("wrench click obj=0x{:x} off={}", cmd.arg0,
                  (cmd.arg1 & 2U) != 0U);
          return 0;
"""

new_block = """          // YRpp compiles WhatAmI/CanBeRepaired/SetRepairState down to stubs
          // (RT/R0/RX), so classify through the vtable wrapper.
          if (ra2::abi::AbstractClass_WhatAmI::call(
                  cb->abi(), reinterpret_cast<AbstractClass*>(
                                  static_cast<std::uintptr_t>(cmd.arg0))) !=
              AbstractType::Building) {
            return 29;
          }
          // Recording NETWORK_EVENT_Repair succeeds but never touches the
          // flag (r45: HP and cash flat on every press).  The sidebar button
          // is BuildingClass::ToggleRepairMode, so read the live flag and
          // call only on a mismatch -- a retry must not switch an active
          // repair back off.
          auto* building = reinterpret_cast<BuildingClass*>(
              static_cast<std::uintptr_t>(cmd.arg0));
          const bool want_on = (cmd.arg1 & 2U) == 0U;
          if (building->IsBeingRepaired != want_on) {
            BuildingClassToggleRepairMode::call(
                cb->abi(), static_cast<std::uintptr_t>(cmd.arg0));
          }
          return 0;
"""

n = text.count(anchor)
if n != 1:
    raise SystemExit(f"namespace anchor count={n}")
text = text.replace(anchor, add, 1)

m = text.count(old_block)
if m != 1:
    raise SystemExit(f"repair block count={m}")
text = text.replace(old_block, new_block, 1)

p.write_text(text)
print("TOGGLE_REPAIR_PATCH_OK")
