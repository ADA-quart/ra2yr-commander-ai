# Review package - Task 3 (snapshot diff, no git)

## Files in scope
- runs/_abl_eval.py

## Diff (unified, with context)

```diff
--- a/runs/_abl_eval.py
+++ b/runs/_abl_eval.py
@@ -1,4 +1,5 @@
-"""Score BC checkpoints on named validation sets: masked CE, masked TOP1, mode mix.
+"""Score BC checkpoints on named validation sets: masked CE, masked TOP1/TOP5,
+label coverage, mode mix.
 
 This is the three-tier gate's measurement tool.  `train_commander_bc_v2.py` only
 reports *train* epoch losses, so every "the model got better" claim so far was an
@@ -10,6 +11,14 @@
 mask -- the unmasked logits are never ordered, so their argmax is not what the
 deployed actor ever sees.
 
+TOP1 alone cannot tell "this head has no supervision in this set" from "this
+head is badly ranked": both print 0.000.  `ABL_COV` therefore prints, per head,
+`labelled/distinct/mean legal columns` over the whole validation set, and the
+wide heads (>= 256 columns, where TOP1 is meaningless at a few hundred labels)
+additionally get a masked TOP5.  `target_cell` is measured on the coarse
+64x64 (4096-column) grid because that is the grid `CommanderBCDatasetV2`
+trains on, so its `leg` is not the fine-grid number quoted in the corpus audit.
+
 Usage:
   python runs/_abl_eval.py --model v500=runs/abl/bc_v500.pt \
       --val incorpus=runs/abl/val_old.npz --val heldout=runs/abl/val_c4.npz
@@ -51,6 +60,21 @@
     cnt = {n: 0 for n in HEADS}
     hit = {n: 0 for n in HEADS}
     legal = {n: 0 for n in HEADS}
+    top5 = {n: 0 for n in HEADS}
+    # Top-5 is only informative on the wide heads; on a handful of columns it
+    # says nothing that top-1 does not already say.
+    wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}
+    # Coverage is a property of the whole set, not of a batch, so it is pure
+    # numpy outside the loop: head -> (labelled, distinct, mean legal columns).
+    # `labelled` counts rows with label >= 0; top-1/top-5 divide by the rows
+    # that are also inside their own mask, so the two are the same subset as
+    # long as no label falls outside its mask (bc3: none do).
+    cov = {}
+    for name in HEADS:
+        vals = np.asarray(ds.labels[name])
+        labelled = vals[vals >= 0]
+        cov[name] = (int(labelled.size), int(np.unique(labelled).size),
+                     int(np.asarray(ds.masks[name]).sum(1).mean()))
     pred_mode: collections.Counter = collections.Counter()
     label_mode: collections.Counter = collections.Counter()
     dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
@@ -74,6 +98,10 @@
                 continue
             pred = (logits[name] + NEG * (~msk)).argmax(dim=1)
             hit[name] += int((pred[ok] == lab[ok]).sum())
+            if wide_n[name]:
+                picks = (logits[name] + NEG * (~msk)).topk(5, dim=1)[1]
+                top5[name] += int((picks[ok] == lab[ok, None])
+                                  .any(dim=1).sum())
             legal[name] += int(ok.sum())
             if name == "mode":
                 for p, l in zip(pred[ok].tolist(), lab[ok].tolist()):
@@ -83,6 +111,8 @@
     return {
         "ce": {n: tot[n] / max(1, cnt[n]) for n in HEADS},
         "top1": {n: hit[n] / max(1, legal[n]) for n in HEADS},
+        "top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]},
+        "cov": cov,
         "labelled": legal["mode"],
         "pred_mode": {k: round(v / m, 3) for k, v in pred_mode.most_common()},
         "label_mode": {k: round(v / m, 3) for k, v in label_mode.most_common()},
@@ -127,10 +157,16 @@
             model.eval()
             t0 = time.time()
             r = score(model, ds, args.device, args.batch_size)
-            print("ABL_EVAL model=%s tier=%s n=%d %s"
+            cov = r["cov"]
+            print("ABL_EVAL model=%s tier=%s n=%d %s %s"
                   % (name, tier, r["labelled"],
                      " ".join("top1_%s=%.3f" % (h, r["top1"][h])
-                              for h in HEADS)), flush=True)
+                              for h in HEADS),
+                     " ".join("top5_%s=%.3f" % (h, r["top5"][h])
+                              for h in HEADS if h in r["top5"])), flush=True)
+            print("ABL_COV model=%s tier=%s %s" % (name, tier, " ".join(
+                "%s=%d/%d/leg%.0f" % (h, cov[h][0], cov[h][1], cov[h][2])
+                for h in HEADS)), flush=True)
             print("ABL_CE model=%s tier=%s %s (%.0fs)"
                   % (name, tier,
                      " ".join("ce_%s=%.3f" % (h, r["ce"][h]) for h in HEADS),
```
