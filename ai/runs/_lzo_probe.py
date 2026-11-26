import base64, re, struct, sys
from pathlib import Path
sys.path.insert(0, r'C:\Projects\hsjj\ai')
from env.ra2_map import lzo1x_decompress_safe
text=Path(r"C:\Projects\hsjj\ai\game_ai1\Maps\Yuri's Revenge\2_across_the_frost.map").read_text(errors='replace')
sec=re.search(r'\[IsoMapPack5\](.*?)(?=\n\[)',text,re.S).group(1)
pairs=[]
for line in sec.splitlines():
    if '=' in line:
        k,v=line.split('=',1); pairs.append((int(k),v))
b=base64.b64decode(''.join(v for k,v in sorted(pairs)))
c,u=struct.unpack_from('<HH',b,0)
p=b[4:4+c]
print('block',c,u,len(p))
for off in range(12):
    try:
        out=lzo1x_decompress_safe(p[off:],8192)
        print('OK',off,len(out),out[:32].hex())
    except Exception as e:
        print('ERR',off,type(e).__name__,str(e)[:100])
