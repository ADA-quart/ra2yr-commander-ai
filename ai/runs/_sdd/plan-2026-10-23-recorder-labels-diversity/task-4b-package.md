# Review package - Task 4b (snapshot diff, no git)

## Files in scope
- runs/_retrofit_apply.py

## Diff (unified, with context)

```diff
--- a/runs/_retrofit_apply.py
+++ b/runs/_retrofit_apply.py
@@ -23,18 +23,29 @@
 The `int(...)`-then-`// 256` integer semantics are `native_commander_adapter
 ._object_cell:483-486` verbatim; nothing is rounded.
 
-Rules that shape this (controller rulings R13/R15)
---------------------------------------------------
+Rules that shape this (rulings R13/R15; guard level corrected by R16)
+----------------------------------------------------------------------
 * The cell is a FINE index (`y * 512 + x`), never a coarse one:
   `env/train_commander_bc_v2.py:105-116` coarse-ifies `label_target_cell` on
   load, so writing a coarse index would be divided by 8 twice.
-* A cell is written only when the row's own `mask_target_cell` (the fine-grid
-  mask, `(N, 512*512)`, index `y * 512 + x`) allows it -- the same guard the
-  recorder applies to new recordings (`label_with_target_cell`, Task 2).
-  `masked_ce:171-176` already does `valid &= masks.gather(...)`, so an illegal
-  label would contribute no gradient anyway; leaving it in the file would only
-  make the coverage count and the scored count disagree.  This is a coverage
-  discount, not a corruption fix.
+* A cell is written only when the coarse 8x8-cell block containing it is legal
+  in that row's `mask_target_cell` (controller ruling R16; the guard level was
+  corrected from "fine bit set" to "block legal").  The guard level is block
+  because the deployment path never sees a fine cell:
+  `env/commander_policy_v2.py:14` `CELL_GRID = 64` makes the policy's cell head
+  a 64x64 *coarse* joint map (`logits["target_cell"] = cell` indexes it), and
+  `env/eval_commander_v2.py` ("The policy head is a 64x64 coarse joint grid.  A
+  coarse block's center is often not itself a legal cell, so resolve it to the
+  nearest legal fine cell inside the chosen block") then re-derives the fine
+  cell at the other end.  Supervision therefore only needs the block to be
+  legal, which is exactly `train_commander_bc_v2.coarse_mask:75-79`'s
+  `any(axis=(2, 4))` construction and the reduction the accepted probe
+  `runs/_retrofit_probe.py:33-35` uses.  A building's own footprint is not
+  passable while its block nearly always is, so a fine-bit guard would discard
+  the rows the location head most needs.  Keep the reduction identical to the
+  loader's, so the coverage count and the scored count agree: `masked_ce` does
+  `valid &= masks.gather(...)`, and the mask it gathers is the coarse one.
+  This is a coverage discount, not a corruption fix.
 * An existing `label_target_cell >= 0` is never overwritten (the 145 constant
   SCOUT labels stay exactly as they are).
 * `allow_pickle=False` everywhere.
@@ -136,40 +147,45 @@
         blocked("derived cell outside the row's own map extent")
     fine = fy * FINE + fx
 
-    # ---- fine-mask guard (gather only the candidate rows' slices) ---------
+    # ---- guard: coarse-block legality (R16) --------------------------------
+    # The write guard is the block test the loader itself applies: gather the
+    # candidate rows' fine mask, reduce it with the identical
+    # (n, 64, 8, 64, 8).any(axis=(2, 4)) construction of
+    # train_commander_bc_v2.coarse_mask:75-79, and ask whether the block
+    # containing the derived fine cell is legal.  The stored label stays a FINE
+    # index; only the guard level changed.
     mk = d["mask_target_cell"]
-    legal = np.zeros(cand.size, dtype=bool)
-    step = 256
-    for start in range(0, cand.size, step):
-        r = cand[start:start + step]
-        c = fine[start:start + step]
-        legal[start:start + step] = np.asarray(mk[r, c], dtype=np.int8) > 0
-        del r, c
+    coarse_idx = (fy // COARSE) * 64 + (fx // COARSE)
+    cm = (mk[cand].reshape(cand.size, FINE, FINE)
+          .reshape(cand.size, 64, COARSE, 64, COARSE).any(axis=(2, 4))
+          .reshape(cand.size, 4096).astype(bool))
+    legal = cm[idx, coarse_idx]
     kind = np.rint(ent[cand, slot_c, 6].astype(np.float64)
                    * 5.0).astype(np.int64)
     KNAMES = {0: "ANY", 1: "BUILDING", 2: "INFANTRY", 3: "VEHICLE",
               4: "AIRCRAFT"}
-    print("RETROFIT fine_legality=%.4f legal=%d of %d"
+    print("RETROFIT block_legality=%.4f legal=%d of %d  (R16 write guard)"
           % (float(legal.mean()), int(legal.sum()), cand.size), flush=True)
+    # Fine-bit legality, reported side by side with the block figure: the
+    # per-kind gap between the two is the evidence for the R16 guard level.
+    # Reference only -- it no longer gates any write.
+    fine_legal = np.zeros(cand.size, dtype=bool)
+    step = 256
+    for start in range(0, cand.size, step):
+        r = cand[start:start + step]
+        c = fine[start:start + step]
+        fine_legal[start:start + step] = np.asarray(mk[r, c],
+                                                    dtype=np.int8) > 0
+        del r, c
+    print("RETROFIT fine_legality=%.4f legal=%d  (reference only)"
+          % (float(fine_legal.mean()), int(fine_legal.sum())), flush=True)
     for k in sorted(set(kind.tolist())):
         m = kind == k
-        print("RETROFIT kind=%s(%s) n=%d fine=%.3f"
+        print("RETROFIT kind=%s(%s) n=%d fine=%.3f block=%.3f"
               % (KNAMES.get(int(k), k), k, int(m.sum()),
-                 float(legal[m].mean())), flush=True)
-    # coarse (any-cell-in-block) view, for the error-budget / coverage report
-    # only -- the reduction matches train_commander_bc_v2.coarse_mask:75-79.
-    coarse_idx = (fy // COARSE) * 64 + (fx // COARSE)
-    cm = (mk[cand].reshape(cand.size, FINE, FINE)
-          .reshape(cand.size, 64, COARSE, 64, COARSE).any(axis=(2, 4))
-          .reshape(cand.size, 4096).astype(bool))
-    cl = cm[idx, coarse_idx]
-    print("RETROFIT coarse_mask_legality=%.4f legal=%d  (reference only)"
-          % (float(cl.mean()), int(cl.sum())), flush=True)
-    for k in sorted(set(kind.tolist())):
-        m = kind == k
-        print("RETROFIT kind=%s(%s) coarse=%.3f"
-              % (KNAMES.get(int(k), k), k, float(cl[m].mean())), flush=True)
-    del cm
+                 float(fine_legal[m].mean()), float(legal[m].mean())),
+              flush=True)
+    del cm, fine_legal
 
     # ---- error budget: floor vs round on the reconstructed leptons --------
     rx = np.rint(x_lep).astype(np.int64) // CELL_LEPTONS
@@ -177,6 +193,12 @@
     diff_fine = int(((rx != fx) | (ry != fy)).sum())
     diff_coarse = int((((rx // COARSE) != (fx // COARSE))
                        | ((ry // COARSE) != (fy // COARSE))).sum())
+    # The budget rows are reported over all candidates (level-independent), but
+    # say how many of them the R16 guard actually writes, so the number cannot
+    # silently move because the guard changed.
+    dfm = (rx != fx) | (ry != fy)
+    dcm = (((rx // COARSE) != (fx // COARSE))
+           | ((ry // COARSE) != (fy // COARSE)))
     tol = np.finfo(np.float32).eps * np.maximum(np.abs(x_lep), np.abs(y_lep))
     edge_x = np.minimum(x_lep % CELL_LEPTONS,
                         CELL_LEPTONS - x_lep % CELL_LEPTONS)
@@ -185,8 +207,10 @@
     near_edge = int((np.minimum(edge_x, edge_y) < 1e-3).sum())
     near_tol = int((np.minimum(edge_x, edge_y) < tol).sum())
     print("RETROFIT budget floor_vs_round_fine=%d coarse=%d "
+          "written_of_fine_diff=%d written_of_coarse_diff=%d "
           "within_1e-3_lepton_of_cell_edge=%d within_float32_tol=%d"
-          % (diff_fine, diff_coarse, near_edge, near_tol), flush=True)
+          % (diff_fine, diff_coarse, int((dfm & legal).sum()),
+             int((dcm & legal).sum()), near_edge, near_tol), flush=True)
 
     # ---- self-consistency round trip -------------------------------------
     ex = ent[cand, slot_c, 2].astype(np.float64)
@@ -212,7 +236,7 @@
     write_sel = cand[legal]
     new_cell[write_sel] = fine[legal]
     written = int((new_cell != old_cell).sum())
-    print("RETROFIT written=%d kept_illegal=%d"
+    print("RETROFIT written=%d kept_block_illegal=%d"
           % (written, int((~legal).sum())), flush=True)
     if written < 1:
         blocked("nothing to write")
@@ -282,8 +306,17 @@
     dm = ds.masks["target_cell"]
     safe_dl = np.clip(dl, 0, dm.shape[1] - 1)
     scored = int(((dl >= 0) & dm[np.arange(len(dl)), safe_dl]).sum())
+    labelled_ds = int((dl >= 0).sum())
     print("CHECK6 dataset_scored_in_coarse_mask=%d of labelled=%d"
-          % (scored, int((dl >= 0).sum())), flush=True)
+          % (scored, labelled_ds), flush=True)
+    # The coherence property the guard exists for: every label training will
+    # count is a label training will actually score.  Under R16 the guard level
+    # is the loader's own level, so this must hold exactly.
+    print("CHECK6 coherence_labelled_eq_scored=%s labelled_not_scored=%d"
+          % (scored == labelled_ds, labelled_ds - scored), flush=True)
+    if scored != labelled_ds:
+        blocked("coverage/scored disagreement: %d of %d"
+                % (scored, labelled_ds))
     if obs_v != 3:
         blocked("obs_version is %s, expected 3" % obs_v)
 
```
