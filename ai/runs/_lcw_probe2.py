import struct,sys
from pathlib import Path
sys.path.insert(0,r'C:\Projects\hsjj\ai')
from env.ra2_map import parse_ini,_decode_numbers,lcw_decompress
p=Path(r"C:\Projects\hsjj\ai\game_ai1\Maps\Yuri's Revenge\2_across_the_frost.map")
ini=parse_ini(p.read_text(errors='replace'))
for name in ('OverlayPack','OverlayDataPack'):
    b=_decode_numbers(ini[name]); pos=0; parts=[]; total=0
    while pos<len(b):
        c,u=struct.unpack_from('<HH',b,pos); pos+=4
        parts.append(b[pos:pos+c]); pos+=c; total+=u
    try:
        o=lcw_decompress(b''.join(parts),total)
        print(name,'continuous OK',len(o),o[:16].hex(),o[-16:].hex())
    except Exception as e:
        print(name,'continuous ERR',e)
