from pathlib import Path
import struct
p=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe'); b=p.read_bytes(); base=0x400000
pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
secs=[]
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8); secs.append((name,va,vs,rs,rp))
def off(va):
 r=va-base
 for n,va0,vs,rs,rp in secs:
  if va0<=r<va0+max(vs,rs): return rp+r-va0
 raise ValueError(hex(va))
for va in [0x81db78,0x81db70,0x81db68,0x81db60,0x81db58,0x81db50,0x81db48,0x81db3c,0x81db30,0x81db24]:
 o=off(va); print(hex(va),b[o:b.find(b'\0',o)].decode('latin1','replace'))
