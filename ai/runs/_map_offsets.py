import struct
from pathlib import Path
b=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe').read_bytes(); pe=struct.unpack_from('<I',b,0x3c)[0]; n=struct.unpack_from('<H',b,pe+6)[0]; o=struct.unpack_from('<H',b,pe+20)[0]; st=pe+24+o
for i in range(n):
 x=st+i*40; name=b[x:x+8].split(b'\0')[0].decode('latin1'); vs,va,rs,rp=struct.unpack_from('<IIII',b,x+8)
 for fo in (0x836e7,0x837ce,0x322469):
  if rp<=fo<rp+rs: print(hex(fo),name,hex(0x400000+va+fo-rp))
