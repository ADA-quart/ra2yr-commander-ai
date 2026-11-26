import struct
from pathlib import Path
p=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe'); b=p.read_bytes(); base=0x400000
pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
secs=[]
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8); secs.append((name,va,vs,rs,rp))
def off(va): return next(rp+(va-base-x[1]) for x in secs if x[1]<=va-base<x[1]+max(x[2],x[3]))
def vaof(ofs): return next(base+x[1]+ofs-x[4] for x in secs if x[4]<=ofs<x[4]+x[3])
names=['none','flak','plate','light','medium','heavy','wood','steel','concrete']
addrs={}
for s in names:
 needle=s.encode()+b'\0'; pos=0; hits=[]
 while True:
  pos=b.find(needle,pos)
  if pos<0: break
  hits.append(vaof(pos)); pos+=1
 addrs[s]=hits
 print(s,[hex(x) for x in hits[:10]])
# scan data-oriented sections for pointer sequences containing at least three armor names in enum order
for secname,va,vs,rs,rp in secs:
 if secname not in ('.rdata','.data'): continue
 for i in range(0,rs-32,4):
  vals=struct.unpack_from('<8I',b,rp+i)
  if all(vals[j]==addrs[names[j]][0] for j in range(min(8,len(names))) if addrs[names[j]]):
   print('TABLE',secname,hex(base+va+i),[hex(x) for x in vals])
