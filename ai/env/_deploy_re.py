"""Offline disassembly of the YR deploy routine family (scratch RE helper)."""
import io
import json
import struct
import sys

from capstone import CS_ARCH_X86, CS_MODE_32, Cs

EXE = sys.argv[1] if len(sys.argv) > 1 else r"C:\Projects\hsjj\game\gamemd.exe"


class PE:
    def __init__(self, path):
        with open(path, "rb") as fh:
            self.blob = fh.read()
        nt = struct.unpack_from("<I", self.blob, 0x3C)[0]
        magic = struct.unpack_from("<H", self.blob, nt + 24)[0]
        fmt = "<Q" if magic == 0x20B else "<I"
        at = 0x28 if magic == 0x20B else 0x1C
        self.image_base = struct.unpack_from(fmt, self.blob, nt + 24 + at)[0]
        nsec = struct.unpack_from("<H", self.blob, nt + 6)[0]
        size_opt = struct.unpack_from("<H", self.blob, nt + 20)[0]
        sec = nt + 24 + size_opt
        self.sections = []
        for i in range(nsec):
            o = sec + 40 * i
            name = self.blob[o:o + 8].rstrip(b"\0").decode("latin-1")
            vsize, va, vsz, rawptr = struct.unpack_from("<IIII", self.blob, o + 8)
            self.sections.append((name, self.image_base + va, vsz, rawptr, vsize))

    def off(self, va):
        for name, sva, vsz, rawptr, vsize in self.sections:
            if sva <= va < sva + max(vsz, vsize):
                return rawptr + (va - sva)
        raise ValueError("bad VA 0x%X" % va)

    def read(self, va, n):
        return self.blob[self.off(va):self.off(va) + n]

    def u32(self, va):
        return struct.unpack("<I", self.read(va, 4))[0]


def dis(pe, va, n, label):
    print("=== %s  VA=0x%X ===" % (label, va))
    md = Cs(CS_ARCH_X86, CS_MODE_32)
    md.detail = False
    for ins in md.disasm(pe.read(va, n), va):
        print("  0x%06X  %-8s %-30s %s"
              % (ins.address, ins.mnemonic, ins.op_str,
                 " ".join("%02X" % b for b in ins.bytes)))
    print()


pe = PE(EXE)
print("exe=%s image_base=0x%X" % (EXE, pe.image_base))
for name, sva, vsz, rawptr, vsize in pe.sections:
    print("SEC %-8s VA=0x%06X VSz=0x%X RSz=0x%X RP=0x%X"
          % (name, sva, vsize, vsz, rawptr))

dis(pe, 0x6EF9E0, 60, "TechnoClass::IsDeployed")
dis(pe, 0x746DB0, 40, "TechnoClass::HasDeployFlags")
dis(pe, 0x7393C0, 60, "Deploy entry (YRpp UnitClass::TryToDeploy)")
dis(pe, 0x6FBFA0, 24, "SelectObject (known-good control)")
dis(pe, 0x6FFE00, 24, "ClickEvent (known-good control)")

# InfantryClass vtable: find slot whose target is the deploy-related fns, and
# generally dump the tail slots near the TechnoClass IsDeployed index.
DEPLOY_FNS = {0x6EF9E0: "IsDeployed", 0x7393C0: "Deploy/TryToDeploy",
              0x746DB0: "HasDeployFlags", 0x6F6CA0: "FinishDeploy",
              0x6F6AC0: "CleanupDeploy", 0x51D6F0: "Inf.ProcessDeployAction",
              0x4DEAE0: "Foot.DeployAction", 0x4D7330: "Foot.ProcessDeploy",
              0x6AFD60: "ProcessDeployAction(global)", 0x738D30: "DeployToBuilding",
              0x739AC0: "SimpleDeployerDeploy", 0x7192F0: "UnitClass.Deploy"}

rtti = json.load(io.open(r"C:\Projects\hsjj\ai\vendor\RA2YR_ReSource\anchors"
                         r"\rtti_vtable_class.json", encoding="utf-8"))
by_class = {}
for addr, meta in rtti["vtables"].items():
    by_class.setdefault(meta.get("class"), []).append(int(addr, 16))

for cls in ("TechnoClass", "InfantryClass", "UnitClass", "FootClass"):
    for vt in sorted(by_class.get(cls, [])):
        try:
            vals = [pe.u32(vt + 4 * i) for i in range(260)]
        except Exception as exc:  # noqa: BLE001
            print("%s vtable 0x%X unreadable: %s" % (cls, vt, exc))
            continue
        hits = [(i, "%s=0x%X" % (DEPLOY_FNS[v], v))
                for i, v in enumerate(vals) if v in DEPLOY_FNS]
        print("%s vtable 0x%X size~%d deploy-slots: %s"
              % (cls, vt, len(vals), hits))

