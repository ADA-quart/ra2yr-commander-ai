"""v7: trace every StartScenario call (caller, args, game mode)."""
from pathlib import Path

SRC = Path.home() / "ra2yrcpp" / "src" / "hooks_yr.cpp"
src = SRC.read_text()

a1 = "DEFINE_HOOK(0x72dfb0, ExitGameLoop, 0x6) {\n"
assert src.count(a1) == 1, "ExitGameLoop anchor"
TRACE = r"""DEFINE_HOOK(0x683AB0, StartScenarioTrace, 0x6) {
  auto* regs = static_cast<X86Regs*>(R);
  u32 ret = 0;
  u32 camp = 0;
  if (regs != nullptr) {
    ret = *reinterpret_cast<u32*>(regs->esp);
    camp = *reinterpret_cast<u32*>(regs->esp + 4U);
  }
  FILE* f = std::fopen(
      "C:\\Projects\\hsjj\\ai\\instances\\env127\\poc_result.txt", "a");
  if (f != nullptr) {
    std::fprintf(f, "[scn] file=%08lx brief=%lu camp=%ld ret=%08lx mode=%ld\n",
                 static_cast<unsigned long>(regs->ecx),
                 static_cast<unsigned long>(regs->edx & 0xffU),
                 static_cast<long>(static_cast<int>(camp)),
                 static_cast<unsigned long>(ret),
                 static_cast<long>(*reinterpret_cast<int*>(0xA8B238U)));
    std::fflush(f);
    std::fclose(f);
  }
  return 0U;
}

"""
src = src.replace(a1, TRACE + a1)
SRC.write_text(src)
print("poc v7 (StartScenario trace) applied")
