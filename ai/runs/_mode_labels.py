import numpy as np, collections
d = np.load("runs/commander_bc3.npz", allow_pickle=False)
print("KEYS", sorted(d.files))
a = d["action"] if "action" in d.files else None
if a is None:
    raise SystemExit("no action array")
print("SHAPE", a.shape)
mode = a[..., 0].astype(np.int64).ravel()
c = collections.Counter(mode.tolist())
tot = sum(c.values())
names = {0:"NOOP",1:"MOVE",2:"ATTACK",3:"DEFEND",4:"HARVEST",5:"RETURN",6:"PRODUCE",7:"BUILD",8:"SCOUT",9:"RETREAT",10:"DEPLOY"}
for k in sorted(c):
    print("%-8s %7d %6.2f%%" % (names.get(k, k), c[k], 100.0*c[k]/tot))
