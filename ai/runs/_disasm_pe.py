import struct,sys
from pathlib import Path
from capstone import Cs, CS_ARCH_X86, CS_MODE_32
p=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe')
b=p.read_bytes()
pe=struct.unpack_from('<I',b,0x3c)[0]
nsec=struct.unpack_from('<H',b,pe+6)[0]
optsz=struct.unpack_from('<H',b,pe+20)[0]
sec=pe+24+optsz
secs=[]
for i in range(nsec):
    o=sec+i*40
    name=b[o:o+8].split(b'\0')[0].decode('latin1')
    vs,va,rs,rp=struct.unpack_from('<IIII',b,o+8)
    secs.append((name,va,vs,rs,rp))
def off(rva):
    for n,va,vs,rs,rp in secs:
        if va<=rva<va+max(vs,rs): return rp+(rva-va)
    raise ValueError(hex(rva))
start=int(sys.argv[1],16); size=int(sys.argv[2],16)
data=b[off(start-0x400000):off(start-0x400000)+size]
md=Cs(CS_ARCH_X86,CS_MODE_32); md.detail=False
for ins in md.disasm(data,start):
    print(f'{ins.address:08x}: {ins.bytes.hex():<24} {ins.mnemonic:<8} {ins.op_str}')
