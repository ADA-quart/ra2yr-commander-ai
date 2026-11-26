from pathlib import Path
import struct
from capstone import Cs,CS_ARCH_X86,CS_MODE_32
b=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe').read_bytes(); base=0x400000
pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
secs=[]
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8); secs.append((name,va,vs,rs,rp))
name,va,vs,rs,rp=next(x for x in secs if x[0]=='.text'); data=b[rp:rp+rs]; md=Cs(CS_ARCH_X86,CS_MODE_32)
pos=0; cnt=0
while True:
 pos=data.find(b'\xdd\x84',pos)
 if pos<0: break
 pos+=1
 ins=next(md.disasm(data[pos:pos+10],base+va+pos),None)
 if ins and 'qword ptr' in ins.op_str and '+ 0xa0' in ins.op_str.lower():
  print(hex(ins.address),ins.bytes.hex(),ins.mnemonic,ins.op_str); cnt+=1
print('count',cnt)
