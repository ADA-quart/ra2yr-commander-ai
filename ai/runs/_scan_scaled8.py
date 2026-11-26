import struct
from pathlib import Path
from capstone import Cs, CS_ARCH_X86, CS_MODE_32
p=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe'); b=p.read_bytes()
pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
secs=[]
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8); secs.append((name,va,vs,rs,rp))
name,va,vs,rs,rp=next(x for x in secs if x[0]=='.text')
data=b[rp:rp+rs]; md=Cs(CS_ARCH_X86,CS_MODE_32)
out=[]
for ins in md.disasm(data,va+0x400000):
 s=ins.op_str.lower().replace(' ','')
 if '*8' in s:
  out.append(f'{ins.address:08x}: {ins.bytes.hex():<24} {ins.mnemonic:<8} {ins.op_str}')
Path(r'C:\Projects\hsjj\ai\runs\_scaled8.txt').write_text('\n'.join(out),encoding='utf-8')
print('count',len(out))
