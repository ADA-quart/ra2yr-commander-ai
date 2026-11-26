# Review package - Task 4 (snapshot diff, no git)

## Files in scope
- runs/_retrofit_probe.py

## Diff (unified, with context)

```diff
--- a/runs/_retrofit_probe.py
+++ b/runs/_retrofit_probe.py
@@ -0,0 +1,54 @@
+"""Can bc3's attack labels be given a cell after the fact?  No engine needed.
+
+The corpus stores each object's coordinate normalised by the map extent, but the
+extent itself was never saved, so the fine cell is recoverable only up to one
+unknown scale per axis.  `mask_target_cell` is the second source: legal =
+passable and known, so the known region bounds the candidate width.  Assume a
+square map (if the true map is not square the best legality fraction will be
+poor and the probe aborts, which is a valid answer).
+"""
+from __future__ import annotations
+
+import sys
+from pathlib import Path
+
+import numpy as np
+
+AI = Path(__file__).resolve().parents[1]
+sys.path.insert(0, str(AI))
+
+d = np.load(AI / "runs/commander_bc3.npz", allow_pickle=False)
+ent = d["entities"].astype(np.float64)
+slot = d["label_target_slot"]
+rows = np.nonzero(slot >= 0)[0]
+vis = d["entity_mask"][rows, slot[rows]]
+nx = ent[rows, slot[rows], 2]
+ny = ent[rows, slot[rows], 3]
+print("RETROFIT rows=%d visible=%.3f nx=[%.3f,%.3f] ny=[%.3f,%.3f]"
+      % (rows.size, float(vis.mean()), nx.min(), nx.max(),
+         ny.min(), ny.max()), flush=True)
+
+# 2164 x 262144 int8 (~570 MB) once, then the coarse view (~9 MB) is what the
+# width sweep reads.
+cm = (d["mask_target_cell"][rows].reshape(rows.size, 512, 512)
+      .reshape(rows.size, 64, 8, 64, 8).any(axis=(2, 4))
+      .reshape(rows.size, 4096).astype(bool))
+del d, ent
+best = (0, -1.0, 0)
+for width in range(64, 513):
+    cx = np.clip((nx * width).astype(np.int64) // 8, 0, 63)
+    cy = np.clip((ny * width).astype(np.int64) // 8, 0, 63)
+    idx = cy * 64 + cx
+    ok = cm[np.arange(rows.size), idx]
+    legality = float(ok.mean())
+    distinct = int(np.unique(idx[ok]).size)
+    if legality > best[1]:
+        best = (width, legality, distinct)
+    if width % 64 == 0:
+        print("RETROFIT w=%d legality=%.3f distinct=%d"
+              % (width, legality, distinct), flush=True)
+width, legality, distinct = best
+print("RETROFIT_BEST width=%d legality=%.3f distinct_coarse=%d"
+      % (width, legality, distinct), flush=True)
+print("RETROFIT-ABORT" if legality < 0.90 or distinct < 50 else "RETROFIT-OK",
+      flush=True)
```
