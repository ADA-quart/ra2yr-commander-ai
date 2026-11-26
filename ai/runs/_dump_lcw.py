import struct,sys
from pathlib import Path
sys.path.insert(0,r'C:\Projects\hsjj\ai')
from env.ra2_map import parse_ini,_decode_numbers
p=Path(r"C:\Projects\hsjj\ai\game_ai1\Maps\Yuri's Revenge\2_across_the_frost.map")
ini=parse_ini(p.read_text(errors='replace'))
b=_decode_numbers(ini['OverlayPack'])
pos=0
for i in range(2):
    c,u=struct.unpack_from('<HH',b,pos); pos+=4
    if i==1: Path(r'C:\Projects\hsjj\ai\runs\_lcw_block1.bin').write_bytes(b[pos:pos+c])
    pos+=c
print('dumped')
