# Review package - Task 3f (snapshot diff, no git)

## Files in scope
- runs/_abl_eval.py

## Diff (unified, with context)

```diff
--- a/runs/_abl_eval.py
+++ b/runs/_abl_eval.py
@@ -13,11 +13,25 @@
 
 TOP1 alone cannot tell "this head has no supervision in this set" from "this
 head is badly ranked": both print 0.000.  `ABL_COV` therefore prints, per head,
-`labelled/distinct/mean legal columns` over the whole validation set, and the
-wide heads (>= 256 columns, where TOP1 is meaningless at a few hundred labels)
-additionally get a masked TOP5.  `target_cell` is measured on the coarse
-64x64 (4096-column) grid because that is the grid `CommanderBCDatasetV2`
-trains on, so its `leg` is not the fine-grid number quoted in the corpus audit.
+one `[lab/dist/legLab(legAll)]` field: `lab` = rows carrying a label, `dist` =
+distinct values among those labels, `legLab` = mean legal columns over *the
+labelled rows* (the grid TOP5 is actually ranked against) and `legAll` = the
+same mean over all N rows of the set -- the number the first version of this
+tool printed, so it stays comparable with the corpus audit (both leg fields
+are int-floored, as there).  Two markers follow the fields:
+`DEGENERATE=head:distN` for every head with `dist <= 1` (dist 1 = one label
+value, so a `top5=1.000` beside a `top1=0.000` is coverage collapse, not
+ranking; dist 0 = this set has no labels for that head, and with no labelled
+rows to measure both leg fields carry the whole-set width), and
+`SUBSET_DIFF=head(covN!=scoredM)` for every head whose labelled count differs
+from the count of rows TOP1/TOP5 actually divided by (a label sitting outside
+its own mask).  Without the latter, a dense-label corpus would print
+`target_cell=145/1/...` while the scores came from 0 rows, i.e. exactly the
+ambiguity this line exists to remove.  Only the wide heads (>= 256 columns,
+where TOP1 is meaningless at a few hundred labels) get a masked TOP5.
+`target_cell` is measured on the coarse 64x64 (4096-column) grid because that
+is the grid `CommanderBCDatasetV2` trains on, so its `leg` is not the fine-grid
+number quoted in the corpus audit.
 
 Usage:
   python runs/_abl_eval.py --model v500=runs/abl/bc_v500.pt \
@@ -65,16 +79,28 @@
     # says nothing that top-1 does not already say.
     wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}
     # Coverage is a property of the whole set, not of a batch, so it is pure
-    # numpy outside the loop: head -> (labelled, distinct, mean legal columns).
-    # `labelled` counts rows with label >= 0; top-1/top-5 divide by the rows
-    # that are also inside their own mask, so the two are the same subset as
-    # long as no label falls outside its mask (bc3: none do).
+    # numpy outside the loop: head -> (labelled, distinct, mean legal columns
+    # over the labelled rows, mean legal columns over all N rows).  `labelled`
+    # counts rows with label >= 0, while top-1/top-5 divide by `legal[name]`
+    # above -- rows that are *also* inside their own mask.  The two subsets are
+    # the same only while no label falls outside its mask; that invariant is no
+    # longer just a comment, main() reads "scored" below and prints SUBSET_DIFF
+    # for every head where the two counts disagree.  A head with no labelled
+    # rows has no subset to measure, so legLab falls back to legAll there (the
+    # printed lab=0/dist=0 is what carries the meaning).  Both leg fields are
+    # int()-floored, the convention the first version of this line used, so the
+    # parenthetical stays comparable with the baselines already on record.
     cov = {}
     for name in HEADS:
         vals = np.asarray(ds.labels[name])
-        labelled = vals[vals >= 0]
+        has_lab = vals >= 0
+        labelled = vals[has_lab]
+        cols = np.asarray(ds.masks[name])
+        leg_all = float(cols.sum(1).mean())
+        leg_lab = (float(cols[has_lab].sum(1).mean()) if labelled.size
+                   else leg_all)
         cov[name] = (int(labelled.size), int(np.unique(labelled).size),
-                     int(np.asarray(ds.masks[name]).sum(1).mean()))
+                     int(leg_lab), int(leg_all))
     pred_mode: collections.Counter = collections.Counter()
     label_mode: collections.Counter = collections.Counter()
     dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
@@ -113,6 +139,11 @@
         "top1": {n: hit[n] / max(1, legal[n]) for n in HEADS},
         "top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]},
         "cov": cov,
+        # Rows TOP1/TOP5 were divided by, kept separate from cov's `labelled`
+        # so main() can print SUBSET_DIFF instead of trusting a comment.
+        "scored": {n: int(legal[n]) for n in HEADS},
+        # Pre-existing key, the name is about the *mode* head only: ABL_EVAL's
+        # n= field.  Coverage's labelled-row counts are cov[][0], per head.
         "labelled": legal["mode"],
         "pred_mode": {k: round(v / m, 3) for k, v in pred_mode.most_common()},
         "label_mode": {k: round(v / m, 3) for k, v in label_mode.most_common()},
@@ -158,15 +189,24 @@
             t0 = time.time()
             r = score(model, ds, args.device, args.batch_size)
             cov = r["cov"]
+            scored = r["scored"]
+            degen = ",".join("%s:dist%d" % (h, cov[h][1])
+                             for h in HEADS if cov[h][1] <= 1)
+            drift = ",".join("%s(cov%d/scored%d)" % (h, cov[h][0], scored[h])
+                             for h in HEADS if cov[h][0] != scored[h])
             print("ABL_EVAL model=%s tier=%s n=%d %s %s"
                   % (name, tier, r["labelled"],
                      " ".join("top1_%s=%.3f" % (h, r["top1"][h])
                               for h in HEADS),
                      " ".join("top5_%s=%.3f" % (h, r["top5"][h])
                               for h in HEADS if h in r["top5"])), flush=True)
-            print("ABL_COV model=%s tier=%s %s" % (name, tier, " ".join(
-                "%s=%d/%d/leg%.0f" % (h, cov[h][0], cov[h][1], cov[h][2])
-                for h in HEADS)), flush=True)
+            print("ABL_COV model=%s tier=%s [lab/dist/legLab(legAll)] %s%s%s"
+                  % (name, tier,
+                     " ".join("%s=%d/%d/leg%d(all%d)"
+                              % (h, cov[h][0], cov[h][1], cov[h][2], cov[h][3])
+                              for h in HEADS),
+                     " DEGENERATE=" + degen if degen else "",
+                     " SUBSET_DIFF=" + drift if drift else ""), flush=True)
             print("ABL_CE model=%s tier=%s %s (%.0fs)"
                   % (name, tier,
                      " ".join("ce_%s=%.3f" % (h, r["ce"][h]) for h in HEADS),
```
