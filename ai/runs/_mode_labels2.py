import numpy as np, collections
d = np.load("runs/commander_bc3.npz", allow_pickle=False)
mode = d["label_mode"].astype(np.int64).ravel()
mm = d["mask_mode"]
print("mask_mode", mm.shape, "rows", mm.shape[0])
names = {0:"NOOP",1:"MOVE",2:"ATTACK",3:"DEFEND",4:"HARVEST",5:"RETURN",6:"PRODUCE",7:"BUILD",8:"SCOUT",9:"RETREAT",10:"DEPLOY"}
r = d["reason"]
print("reason dtype", r.dtype, r.shape)
rc = collections.Counter(str(x) for x in r.ravel()[:400])
for k, v in rc.most_common(20):
    print("  %-40s %d" % (k, v))
# legality-conditioned label distribution
prod_legal = mm[..., 6].astype(bool).ravel()
print("PRODUCE legal rows %d/%d (%.1f%%)" % (prod_legal.sum(), len(prod_legal), 100*prod_legal.mean()))
c = collections.Counter(mode[prod_legal].tolist())
tot = sum(c.values())
for k in sorted(c):
    print("   when-legal %-8s %7d %6.2f%%" % (names.get(k, k), c[k], 100.0*c[k]/tot))
noop_legal = mm[..., 0].astype(bool).ravel()
print("NOOP legal rows %d (%.1f%%) label==NOOP %d" % (noop_legal.sum(), 100*noop_legal.mean(), (mode == 0).sum()))
print("obs_version", d["obs_version"], "contract", d["contract_version"])
