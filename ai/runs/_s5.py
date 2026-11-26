from pathlib import Path
lines = Path.home().joinpath("gm.asm").read_text(errors="replace").splitlines()
def dump(addr, before, after, title):
    idx = next(i for i, l in enumerate(lines) if l.strip().startswith(addr + ":"))
    print("=====", title, "(", addr, ")")
    for l in lines[max(0, idx - before):idx + after]:
        print(l)
dump("48cdd3", 40, 20, "caller A of wrapper")
dump("48cfaa", 25, 15, "caller B of wrapper")
dump("68745e", 35, 10, "caller of assign-houses fn A")
dump("68acff", 30, 10, "caller of assign-houses fn B")
