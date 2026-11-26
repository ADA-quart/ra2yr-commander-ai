import struct
from pathlib import Path
p=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe'); b=p.read_bytes(); base=0x400000
pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
secs=[]
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8); secs.append((name,va,vs,rs,rp))
addrs={'none':0x817694,'flak':0x81db78,'plate':0x81db70,'light':0x81db68,'medium':0x81db60,'heavy':0x81db58,'wood':0x81db50,'steel':0x81db48,'concrete':0x81db3c}
for s,a in addrs.items():
 needle=struct.pack('<I',a); hits=[]; pos=0
 while True:
  pos=b.find(needle,pos)
  if pos<0: break
  try:
   sec=next(x for x in secs if x[4]<=pos<x[4]+x[3]); va=base+sec[1]+pos-sec[4]; hits.append((va,sec[0]))
  except StopIteration: pass
  pos+=1
 print(s,hex(a),[(hex(v),n) for v,n in hits[:20]])
