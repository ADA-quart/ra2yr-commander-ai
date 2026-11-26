from pathlib import Path
b=Path(r'C:\Projects\hsjj\ai\game_ai1\gamemd.exe').read_bytes()
patterns={
 'fld_eax_a0':bytes.fromhex('dd80a0000000'),
 'fld_ecx_a0':bytes.fromhex('dd81a0000000'),
 'fld_edx_a0':bytes.fromhex('dd82a0000000'),
 'fld_ebx_a0':bytes.fromhex('dd83a0000000'),
 'fld_esi_a0':bytes.fromhex('dd86a0000000'),
 'fld_edi_a0':bytes.fromhex('dd87a0000000'),
 'movsd_eax_a0':bytes.fromhex('f20f1080a0000000'),
 'movsd_ecx_a0':bytes.fromhex('f20f1081a0000000'),
 'movsd_esi_a0':bytes.fromhex('f20f1086a0000000'),
}
for name,p in patterns.items():
 hits=[]; pos=0
 while True:
  pos=b.find(p,pos)
  if pos<0: break
  hits.append(hex(pos)); pos+=1
 print(name,hits[:20],len(hits))
