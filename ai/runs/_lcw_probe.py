import base64, re, struct, sys
from pathlib import Path
sys.path.insert(0, r'C:\Projects\hsjj\ai')
from env.ra2_map import parse_ini, _decode_numbers, lcw_decompress
p=Path(r"C:\Projects\hsjj\ai\game_ai1\Maps\Yuri's Revenge\2_across_the_frost.map")
ini=parse_ini(p.read_text(errors='replace'))
b=_decode_numbers(ini['OverlayPack'])
print(len(b), struct.unpack_from('<HH',b,0))
pos=0
for bi in range(3):
 c,u=struct.unpack_from('<HH',b,pos); print('block',bi,pos,c,u,b[pos+4:pos+20].hex()); pos+=4+c
 try:
  o=lcw_decompress(b[pos-c:pos],u)
  print('ok',len(o),o[:40].hex())
 except Exception as e:
  print('err',e)
