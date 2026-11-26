"""Map UNIT_ACTION_REPAIR to the sidebar wrench instead of Mission_Capture.

Red Alert 2 repairs a damaged structure when the sidebar repair button is
armed and the structure is clicked; YRpp exposes the same operation as
``ObjectClass::SetRepairState`` (0 off / 1 on / -1 toggle, see
3rdparty/YRpp/ObjectClass.h).  The stock bridge aliased UNIT_ACTION_REPAIR to
Mission_Capture, i.e. it sent an engineer, so no caller could ever press the
wrench.

Wire: FASTCMD_OP_UNIT_ORDER with action=UNIT_ACTION_REPAIR (9), arg0 = the
building's pointer, arg1 bit 1 set = switch the wrench off.  Object slots are
not used; the target resolves from arg0 like FIELD_PROBE does.
"""
from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
text = p.read_text()

anchor = """      case fastbridge::FASTCMD_OP_UNIT_ORDER: {
        ra2yrproto::commands::UnitOrder order;
"""
block = """      case fastbridge::FASTCMD_OP_UNIT_ORDER: {
        if (cmd.action == static_cast<std::uint32_t>(
                              r2p::UnitAction::UNIT_ACTION_REPAIR)) {
          if (cmd.arg0 == 0U) {
            return 22;
          }
          ra2yrproto::ra2yr::Object O;
          O.set_pointer_self(cmd.arg0);
          const auto OE = ctx->get_object_entry(O);
          if (OE.o == nullptr || OE.o->in_limbo()) {
            return 24;
          }
          if (OE.o->pointer_house() != ctx->current_player()->self()) {
            return 28;
          }
          // ObjectEntry stores protobuf views; the wrench itself is a native
          // virtual, so take the live object from the pointer the caller sent.
          auto* obj = reinterpret_cast<ObjectClass*>(
              static_cast<std::uintptr_t>(cmd.arg0));
          if (obj->WhatAmI() != AbstractType::Building) {
            return 29;
          }
          if (!obj->CanBeRepaired()) {
            return 31;
          }
          obj->SetRepairState((cmd.arg1 & 2U) != 0U ? 0 : 1);
          return 0;
        }
        ra2yrproto::commands::UnitOrder order;
"""

n = text.count(anchor)
if n != 1:
    raise SystemExit(f"anchor count={n}")
p.write_text(text.replace(anchor, block, 1))

# Keep the original mapping visible but no longer reachable for the fast path.
old_case = """      case UnitAction::UNIT_ACTION_REPAIR:
        (void)click_mission(r2p::Mission_Capture);
        break;
"""
new_case = """      case UnitAction::UNIT_ACTION_REPAIR:
        // The fast ring intercepts this action and presses the wrench
        // (ObjectClass::SetRepairState); the gRPC fallback keeps the old
        // engineer semantics so an existing client does not change meaning.
        (void)click_mission(r2p::Mission_Capture);
        break;
"""
c = text.count(old_case)
print(f"fallback case count={c}")
if c == 1:
    p.write_text(p.read_text().replace(old_case, new_case, 1))

print("WRENCH_PATCH_OK")
