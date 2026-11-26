"""Locate the InfantryClass vtable by brute-scanning the image for known
InfantryClass virtual targets, then dump the slots around them."""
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

pe = PE(EXE)
blob = pe.blob

FNS = {0x51D6F0: "Inf.ProcessDeployAction", 0x4D5350: "Inf.ProcessDeploy",
       0x5200B0: "Inf.ProcessIdleDeploy", 0x521B60: "Inf.CanInitiateDeploy",
       0x517D90: "Inf.Destruct", 0x514310: "Inf.DeployAnimation",
       0x4D7330: "Foot.ProcessDeploy", 0x4DEAE0: "Foot.DeployAction",
       0x6EF9E0: "Techno.IsDeployed"}

found = {}
for va, name in FNS.items():
    pat = struct.pack("<I", va)
    pos = 0
    hits = []
    while True:
        i = blob.find(pat, pos)
        if i < 0:
            break
        for sname, sva, vsz, rawptr, vsize in pe.sections:
            if rawptr <= i < rawptr + max(vsz, vsize):
                hits.append(sva + (i - rawptr))
        pos = i + 1
    found[name] = hits
    print("%-24s 0x%06X appears at VA: %s"
          % (name, va, ["0x%X" % h for h in hits]))

# A vtable is a run of function pointers; if a hit is inside one, walk back to
# the first entry that is not a code pointer.
print()
for name, hits in found.items():
    for h in hits[:6]:
        n = 0
        base = h
        while n < 400:
            base -= 4
            v = pe.u32(base)
            if not (0x401000 <= v < 0x7E1000):
                base += 4
                break
            n += 1
        slot = (h - base) // 4
        total = 0
        p = base
        while 0x401000 <= pe.u32(p) < 0x7E1000 and total < 400:
            total += 1
            p += 4
        print("%-24s vtable_base=0x%X slot=%d len~%d" % (name, base, slot, total))

# ReSource declares InfantryClass virtuals in this order, so the slot for
# IsDeployed is a fixed distance above ProcessDeploy:
#   IsDeployed, PlayAnim, Mission_Enter, ParaDropApproach, ParaDropOverfly,
#   ProcessDeploy, ProcessDeployAction, ...
md = Cs(CS_ARCH_X86, CS_MODE_32)
for name, hits in found.items():
    for h in hits[:3]:
        base = h
        while 0x401000 <= pe.u32(base - 4) < 0x7E1000:
            base -= 4
        slots = []
        p = base
        while 0x401000 <= pe.u32(p) < 0x7E1000 and len(slots) < 140:
            slots.append(pe.u32(p))
            p += 4
        if name.startswith("Inf."):
            idx = slots.index(h) if h in slots else -1
            if idx < 0:
                continue
            print("\n=== vtable 0x%X via %s slot=%d ===" % (base, name, idx))
            for k in range(max(0, idx - 12), min(len(slots), idx + 4)):
                mark = " <== %s" % FNS.get(slots[k], "")
                print("  [%3d] 0x%06X%s" % (k, slots[k], mark))
            cand = idx - 5
            if cand >= 0:
                print("\n--- inferred InfantryClass::IsDeployed slot [%d] = 0x%X ---"
                      % (cand, slots[cand]))
                for ins in md.disasm(pe.read(slots[cand], 64), slots[cand]):
                    print("  0x%06X  %-8s %-28s %s"
                          % (ins.address, ins.mnemonic, ins.op_str,
                             " ".join("%02X" % b for b in ins.bytes)))
