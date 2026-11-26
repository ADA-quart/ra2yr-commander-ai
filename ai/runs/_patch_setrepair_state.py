"""Call BuildingClass::SetRepairState with its real signature.

gamemd.exe 0x446FF0 disassembly (env1/gamemd.exe, image base 0x400000):
    mov eax, [esp+4]        ; state
    mov esi, ecx            ; this
    cmp eax, -1 / test eax,eax / cmp eax,1   ; toggle / off / on
    ... mov [esi+0x6E8], al  ; IsBeingRepaired
    ret 4

So it is __thiscall with one dword argument, not a no-argument toggle.  The
previous patch called it with zero arguments; the callee's `ret 4` then popped
four bytes of the wrapper frame and every r46 arm died ~25 decisions after its
first press (env1 574->600, env2 1960->1986, env5 1445->1471, env7 1638->1663).

Passing the state explicitly also makes the press idempotent, so the live-flag
read (whose YRpp offset is not verifiable here) is no longer needed.
"""
from pathlib import Path

p = Path("/home/tyts/ra2yrcpp/src/commands_game.cpp")
backup = p.with_suffix(".cpp.bak_toggle2")
if not backup.exists():
    backup.write_text(p.read_text())
text = p.read_text()

old_decl = """namespace {

// Body: IsBeingRepaired = !IsBeingRepaired.  Default Caller codegen is
// __thiscall, so the single pointer argument lands in ECX.
using BuildingClassToggleRepairMode =
    ra2::abi::Caller<0x446FF0U, void __cdecl (*)(std::uintptr_t)>;

}  // namespace
"""
new_decl = """namespace {

// BuildingClass::SetRepairState(int): __thiscall, object in ECX, state on the
// stack (-1 toggle, 0 off, 1 on); the callee ends with `ret 4`.
using BuildingClassSetRepairState =
    ra2::abi::Caller<0x446FF0U, void __cdecl (*)(std::uintptr_t, int)>;

}  // namespace
"""

old_block = """          // Recording NETWORK_EVENT_Repair succeeds but never touches the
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
new_block = """          // Recording NETWORK_EVENT_Repair succeeds but never touches the
          // flag (r45: HP and cash flat on every press).  The sidebar button
          // is BuildingClass::SetRepairState (0x446FF0, `ret 4`), so pass the
          // state explicitly -- that is idempotent, unlike a toggle.
          const int state = (cmd.arg1 & 2U) != 0U ? 0 : 1;
          BuildingClassSetRepairState::call(
              cb->abi(), static_cast<std::uintptr_t>(cmd.arg0), state);
          return 0;
"""

n = text.count(old_decl)
if n != 1:
    raise SystemExit(f"decl count={n}")
text = text.replace(old_decl, new_decl, 1)

m = text.count(old_block)
if m != 1:
    raise SystemExit(f"block count={m}")
text = text.replace(old_block, new_block, 1)

p.write_text(text)
print("SETREPAIRSTATE_PATCH_OK")
