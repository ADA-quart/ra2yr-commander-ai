import struct
from pathlib import Path
s=Path(r'C:\Projects\hsjj\ai\runs\_lcw_block1.bin').read_bytes()
out=bytearray(); pos=0; cmds=0
try:
    while pos < len(s):
        cmd=s[pos]; pos+=1; start=pos-1
        if (cmd & 0x80)==0:
            second=s[pos]; pos+=1; count=((cmd&0x70)>>4)+3; lb=((cmd&0xf)<<8)+second
            if lb<=0 or lb>len(out):
                print('FAIL case2',cmds,'cmd',hex(cmd),'start',start,'out',len(out),'count',count,'lb',lb)
                Path(r'C:\Projects\hsjj\ai\runs\_lcw_py_prefix.bin').write_bytes(out); break
            for _ in range(count): out.append(out[-lb])
        elif (cmd & 0x40)==0:
            count=cmd&0x3f
            if count==0:
                print('END',cmds,'out',len(out),'pos',pos); break
            out.extend(s[pos:pos+count]); pos+=count
        else:
            c3=cmd&0x3f
            if c3==0x3e:
                count=struct.unpack_from('<H',s,pos)[0]; pos+=2; color=s[pos]; pos+=1; out.extend(bytes([color])*count)
            else:
                count=struct.unpack_from('<H',s,pos)[0] if c3==0x3f else c3+3; source=struct.unpack_from('<H',s,pos)[0]; pos+=2
                if source>=len(out):
                    print('FAIL case3/5',cmds,'cmd',hex(cmd),'start',start,'out',len(out),'count',count,'src',source)
                    Path(r'C:\Projects\hsjj\ai\runs\_lcw_py_prefix.bin').write_bytes(out); break
                for _ in range(count): out.append(out[source]); source+=1
        cmds+=1
        if cmds<20: print(cmds-1,hex(cmd),'out',len(out),'pos',pos)
except Exception as e:
    print('EXC',type(e),e,'out',len(out),'pos',pos)
print('final',len(out),'cmds',cmds)
