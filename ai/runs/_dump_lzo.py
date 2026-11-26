import base64, re, struct
from pathlib import Path
p=Path(r"C:\Projects\hsjj\ai\game_ai1\Maps\Yuri's Revenge\2_across_the_frost.map")
text=p.read_text(errors='replace')
sec=re.search(r'\[IsoMapPack5\](.*?)(?=\n\[)',text,re.S).group(1)
pairs=[]
for line in sec.splitlines():
    if '=' in line:
        k,v=line.split('=',1); pairs.append((int(k),v))
b=base64.b64decode(''.join(v for k,v in sorted(pairs)))
c,u=struct.unpack_from('<HH',b,0)
Path(r"C:\Projects\hsjj\ai\runs\_lzo_block0.bin").write_bytes(b[4:4+c])
print(c,u)
