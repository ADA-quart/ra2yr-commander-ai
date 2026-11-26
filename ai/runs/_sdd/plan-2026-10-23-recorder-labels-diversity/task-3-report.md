# Task 3 report — `_abl_eval.py`: coverage + masked top-5

Status: **DONE_WITH_CONCERNS** (code lands and is verified; Step 4's `145/1` string does not
appear on the artifact the brief's command names, and the reason is a data fact, not a tool
defect — details in §4 and §7).

---

## 1. What was implemented

All changes are in `C:\Projects\hsjj\ai\runs\_abl_eval.py` (only file touched; no git used,
no commit attempted).

**Step 1 — coverage, pure numpy, outside the batch loop** (`score()`, after the accumulators):

```python
    cov = {}
    for name in HEADS:
        vals = np.asarray(ds.labels[name])
        labelled = vals[vals >= 0]
        cov[name] = (int(labelled.size), int(np.unique(labelled).size),
                     int(np.asarray(ds.masks[name]).sum(1).mean()))
```

**Step 2 — masked top-5, wide heads only**:

```python
    top5 = {n: 0 for n in HEADS}
    wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}
```

inside the per-batch loop, directly after the existing `hit[name] += ...`:

```python
            if wide_n[name]:
                picks = (logits[name] + NEG * (~msk)).topk(5, dim=1)[1]
                top5[name] += int((picks[ok] == lab[ok, None])
                                  .any(dim=1).sum())
```

(the `.any(...)` is on a second line only to stay at 79 columns; semantics are the brief's.)

Return dict gained:

```python
        "top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]},
        "cov": cov,
```

**Step 3 — printing**: `ABL_EVAL` now carries `top1_*` for all heads plus `top5_*` for the wide
heads only, followed by one `ABL_COV` line per model/tier in the brief's exact format
`head=labelled/distinct/平均合法列数`.  `ABL_CE` / `ABL_MIX` untouched; no new CLI flag, no new
output file, `score()` not restructured.  Module docstring gained one paragraph explaining why
top-1 alone cannot separate "no supervision" from "bad ranking", and that `target_cell` is on the
coarse grid.

Heads classified by the 256-column rule on this contract: **wide** = `unit_slot` 4096,
`target_slot` 4096, `target_cell` 4096 (coarse), `item_id` 1024; **narrow** = `mode` 11,
`group` 4, `queue` 5, `repeat` 4.

**Deviation from the brief's literal snippet (necessary).**  Step 1's snippet binds the names
`lab` and `legal` inside `score()`; `legal` is the batch-loop accumulator dict, so after the
cov block runs, `legal[name] += int(ok.sum())` would raise `IndexError` (numpy array indexed by a
head name) and `lab` would be silently shadowed too.  I renamed the two cov locals to
`vals` / `labelled`, keeping the computed values identical.  Verified by the runs below.

---

## 2. Step 4 verification — command 1 (the brief's literal command)

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_abl_eval.py \
  --model nobal=runs/abl3/bc3_nobal_rfull.pt \
  --val incorpus=runs/abl3/val_bc3.npz
```

Real output (exit 0, 1s):

```
ABL_VAL tier=incorpus path=C:\Projects\hsjj\ai\runs\abl3\val_bc3.npz n=456
ABL_MODEL model=nobal global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL model=nobal tier=incorpus n=456 top1_mode=0.550 top1_group=1.000 top1_unit_slot=0.000 top1_target_slot=0.000 top1_target_cell=0.000 top1_item_id=0.278 top1_queue=0.550 top1_repeat=0.686 top5_unit_slot=0.000 top5_target_slot=0.020 top5_target_cell=0.000 top5_item_id=0.732
ABL_COV model=nobal tier=incorpus mode=456/3/leg10 group=456/1/leg3 unit_slot=0/0/leg37 target_slot=251/76/leg93 target_cell=0/0/leg26 item_id=205/15/leg30 queue=456/4/leg3 repeat=456/2/leg4
ABL_CE model=nobal tier=incorpus ce_mode=0.989 ce_group=0.021 ce_unit_slot=0.000 ce_target_slot=5.946 ce_target_cell=0.000 ce_item_id=2.605 ce_queue=1.112 ce_repeat=0.661 (1s)
ABL_MIX model=nobal tier=incorpus collapse=1.000 label={'ATTACK': 0.55, 'PRODUCE': 0.257, 'BUILD': 0.193} pred={'ATTACK': 1.0}
```

`145/1` does **not** appear here: `runs/abl3/val_bc3.npz` (456 rows) contains **zero** labelled
`target_cell` rows and **zero** labelled `unit_slot` rows.  Checked straight out of the npz,
bypassing the tool: `label_target_cell` for that file has `min=-1, max=-1, (labelled>=0)=0`.
So the brief's "若 `145/1` 没出现，说明验证集切片把列丢了" branch is triggered — the split really
does drop the column, but the tool is provably not at fault (independent numpy read agrees with
what it prints).

## 3. Step 4 verification — command 2 (same tool, corpus that holds the 145 rows)

The 145/1 and 2164 facts were measured on the merged corpus, so the gate has to be checked there.
No artifact was regenerated; `runs/commander_bc3.npz` already existed.

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_abl_eval.py \
  --model nobal=runs/abl3/bc3_nobal_rfull.pt \
  --val fullcorpus=runs/commander_bc3.npz
```

Real output (exit 0, 4s):

```
ABL_VAL tier=fullcorpus path=C:\Projects\hsjj\ai\runs\commander_bc3.npz n=4090
ABL_MODEL model=nobal global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL model=nobal tier=fullcorpus n=4090 top1_mode=0.529 top1_group=0.964 top1_unit_slot=0.548 top1_target_slot=0.048 top1_target_cell=0.000 top1_item_id=0.282 top1_queue=0.565 top1_repeat=0.657 top5_unit_slot=0.966 top5_target_slot=0.191 top5_target_cell=1.000 top5_item_id=0.796
ABL_COV model=nobal tier=fullcorpus mode=4090/5/leg10 group=4090/2/leg3 unit_slot=146/19/leg28 target_slot=2164/194/leg74 target_cell=145/1/leg37 item_id=1780/18/leg22 queue=4090/4/leg3 repeat=4090/2/leg4
ABL_CE model=nobal tier=fullcorpus ce_mode=1.046 ce_group=0.145 ce_unit_slot=2.403 ce_target_slot=4.975 ce_target_cell=4.119 ce_item_id=2.548 ce_queue=1.066 ce_repeat=0.623 (4s)
ABL_MIX model=nobal tier=fullcorpus collapse=1.000 label={'ATTACK': 0.529, 'PRODUCE': 0.262, 'BUILD': 0.173, 'SCOUT': 0.035, 'DEPLOY': 0.0} pred={'ATTACK': 1.0}
```

---

## 4. Ruling R2 gate — result

| gate | expected | measured (tier=fullcorpus) | verdict |
|---|---|---|---|
| `target_cell` labelled | 145 | `target_cell=145/1/leg37` → 145 | **reproduces exactly** |
| `target_cell` distinct | 1 | 1 | **reproduces exactly** |
| `target_slot` labelled | 2164 | `target_slot=2164/194/leg74` → 2164 | **reproduces exactly** |
| `top5_target_slot` present | yes | `top5_target_slot=0.191` | yes (both tiers) |
| `target_cell` `leg` | not 1339 (coarse grid) | **new coarse baseline `leg37`** (mean 37.4 over 4090 rows) | recorded as baseline, tool *not* "fixed" toward 1339 |

Two notes on the coarse baseline:
* The plan's audit table (`docs/plan-2026-10-23-recorder-labels-diversity.md` line 65) reports
  `target_cell legal_cols=1338.6`, which is the **fine** 512×512 mask.  `CommanderBCDatasetV2`
  replaces `masks["target_cell"]` with `coarse_mask(...)` (4096 columns) in `__init__`, so any
  number this tool can print for that head is coarse — 37 is the coarse analogue of 1338.6.
* `cov[][2]` is `int(...)`-truncated per the brief's Step 1, so `leg` is the **floor** of the mean:
  even on a fine grid 1338.6 would print `leg1338`, never `leg1339`.  Mentioning this so nobody
  later reads the truncated field as a rounding bug.
* **`top5_target_cell=1.000` is coarse-grid**, and it is a red flag, not a success: the head has
  one distinct label, so top-5 contains it on every labelled row while `top1_target_cell=0.000`.
  That is precisely the "coverage collapse masquerading as a number" the task exists to expose.

---

## 5. Files changed

* `C:\Projects\hsjj\ai\runs\_abl_eval.py` — docstring (+7 lines), `score()` (+15 lines: cov block,
  `top5`/`wide_n`, 3-line top-5 block, 2 new return keys), `main()` (`ABL_EVAL` gains `top5_*`,
  new `ABL_COV` line, `cov = r["cov"]`).
* No other file touched: `env/*`, `runs/_ablation.sh`, `env/train_commander_bc_v2.py`,
  `docs/*` all unchanged.  No artifacts created or regenerated (the report file is the only new
  file, as instructed).

---

## 6. Self-review findings

* **Same-subset question (the one the dispatch flagged)**: coverage's `labelled` counts rows with
  `label >= 0` over the whole `ds`; top-1/top-5 divide by `legal[name]`, which additionally requires
  the label to be inside its own mask.  I measured the gap on both artifacts:
  `outside-mask labelled = 0` for all eight heads in `commander_bc3.npz` and in `val_bc3.npz`.
  So the printed coverage triple and the top-1/top-5 numbers describe exactly the same rows today;
  a comment in `score()` records the invariant (and that coverage is the larger number if it ever
  breaks).  The DataLoader is `shuffle=False` over the full `ds`, so there is no row subset drift.
* Division by zero: `max(1, legal[n])` keeps `top5_*` at 0.000 for heads with no supervision —
  same convention as `top1`, and `ABL_COV` now says why (e.g. `unit_slot=0/0/leg37`).
* `top5 >= top1` holds on every wide head in both runs (0.966≥0.548, 0.191≥0.048, 1.000≥0.000,
  0.796≥0.282, 0.020≥0.000, 0.732≥0.278) — consistent with top-5 being a superset of top-1.
* Shape safety: `topk` runs on `logits[name] + NEG * (~msk)`, the identical expression the
  pre-existing `pred` argmax already uses, so top-5 cannot fail in a place top-1 did not, and
  `wide_n` (from `ds.masks`) matches the model's width for every head in this contract
  (`unit_slot`/`target_slot` 4096, `item_id` 1024, `target_cell` 4096 coarse).
* Cost: one extra masked-logits materialisation per wide head per batch; 456 rows → 1s,
  4090 rows → 4s (was ~3s).  Negligible for Phase C; kept the brief's literal two-expression form
  rather than hoisting `masked_logits`, per "do not restructure `score()`".
* YAGNI: no per-head top-10, no JSON dump, no flag to widen the top-5 gate, narrow heads are
  omitted from `top5_*` instead of printed as a meaningless duplicate of top-1.
* Style: `%`-formatting, `flush=True`, `ABL_*` prefix, ≤79 columns — the only >79 lines in the
  file are two pre-existing ones (imports / `label_mode`).

---

## 7. Concerns

1. **The val slice carries no cell or unit-slot supervision at all** (`target_cell=0/0`,
   `unit_slot=0/0` on 456 rows, while `train_bc3.npz` holds all 145 cell-labelled rows).
   Any Phase C number for `top1_target_cell` / `top1_unit_slot` on `val_bc3` is therefore
   structurally 0.000 and non-comparable across conditions — the ablation arms cannot be
   distinguished
   on those heads until the split is stratified on the sparse heads (or #91 lands and the labels
   stop being sparse).  This is a data/split finding for Task 4/5, not a `_abl_eval` defect, and it
   is now visible in one printed line.
2. **The brief's Step 4 command as written cannot satisfy its own Expected string.**  I ran it
   verbatim (no numbers were tuned), and additionally ran the corpus that does contain the 145/2164
   rows.  If the controller wants `145/1` inside Phase C's own log, Task 5 should point one
   `--val` tier at `runs/commander_bc3.npz` (or at the train slice, which also has 145/1) —
   a one-line change in `_ablation.sh`, owned by Task 5, not by this task.
3. **`leg` is floor-truncated** (see §4).  Cosmetic, but worth knowing before someone diffs the
   printed log against the plan's audit table.
4. `ABL_COV` is per model/tier and does not depend on the checkpoint; repeated across 4 arms it
   repeats identical strings.  Harmless for a human-read log (`_ablation.sh` does not machine-parse
   `ABL_EVAL`, verified by the controller), but if Task 5 greps, it should grep `ABL_COV` per tier
   rather than assume uniqueness.

---

## 8. Criterion #219 accounting (Step 5)

**#219 数字带覆盖率** — from now on, every model number that enters `docs/route-2026.md` must be
accompanied by **both** the `ABL_EVAL` line and its `ABL_COV` line; a score without coverage is
uninterpretable and does not count.  Concrete effect on existing entries: any historical
`top1_target_cell=0.000` / `top1_unit_slot=0.000` claim from `runs/abl3/eval_D.log` (which has no
`ABL_COV` line) must be re-read as "this set has 0 supervised rows for that head", not as a
model-quality statement — `val_bc3` prints `target_cell=0/0/leg26`, `unit_slot=0/0/leg37`.
The first coverage-bearing baseline recorded by this task, on the existing artifacts:

```
ABL_COV model=nobal tier=fullcorpus mode=4090/5/leg10 group=4090/2/leg3 unit_slot=146/19/leg28 \
target_slot=2164/194/leg74 target_cell=145/1/leg37 item_id=1780/18/leg22 queue=4090/4/leg3 \
repeat=4090/2/leg4
ABL_COV model=nobal tier=incorpus mode=456/3/leg10 group=456/1/leg3 unit_slot=0/0/leg37 \
target_slot=251/76/leg93 target_cell=0/0/leg26 item_id=205/15/leg30 queue=456/4/leg3 \
repeat=456/2/leg4
```

(Backslashes are mine for wrapping; the tool prints each on one line.)

After the final (docstring-only) edits the shipped file was re-run once on the same artifacts and
produced byte-identical `ABL_EVAL` / `ABL_COV` lines, so the output above is what the file on disk
prints today.

---

# Fix report — round 1 (Important 1, Important 2, Minor 4)

Status: **DONE**. All three findings fixed in `C:\Projects\hsjj\ai\runs\_abl_eval.py` (only file
touched; no git, no commit, no artifact created/regenerated). The gate numbers
(`145/1`/`2164`/`146/19`/`outside_mask=0`) and every `ABL_EVAL` / `ABL_CE` / `ABL_MIX` digit still
reproduce byte-identically — verified below.

## F1. What changed

**Important 1 — subset divergence is now printed, not commented.** `score()` returns one extra key
alongside `cov`:

```python
        # Rows TOP1/TOP5 were divided by, kept separate from cov's `labelled`
        # so main() can print SUBSET_DIFF instead of trusting a comment.
        "scored": {n: int(legal[n]) for n in HEADS},
```

`score()` was not restructured (`legal` untouched), and `main()` turns any disagreement into a
marker on the coverage line:

```python
            drift = ",".join("%s(cov%d/scored%d)" % (h, cov[h][0], scored[h])
                             for h in HEADS if cov[h][0] != scored[h])
```

…printed as `" SUBSET_DIFF=" + drift if drift else ""`.  Chose the marker over always printing
`scored` (cheaper, and only noisy when the invariant actually breaks).  The block comment at
`_abl_eval.py:81-92` now says the invariant is enforced by output rather than asserted in prose.

**Important 2 — `leg` now has the same scope as the score it is read against, and both grids are
printed.** Chose **"print both"** over "silently change the third field", because the third field's
value (`leg37`) is already recorded as a baseline by the controller and the plan's Step 1 snippet
mandates the whole-set mean; keeping it visible in parentheses means nobody has to re-derive it.
The primary field is now the labelled-rows mean (the grid TOP5 really was ranked against), the
parenthetical is the old whole-set number:

```python
        cols = np.asarray(ds.masks[name])
        leg_all = float(cols.sum(1).mean())
        leg_lab = (float(cols[has_lab].sum(1).mean()) if labelled.size
                   else leg_all)
        cov[name] = (int(labelled.size), int(np.unique(labelled).size),
                     int(leg_lab), int(leg_all))
```

`cov[name]` is 4-tuple now `(lab, dist, legLab, legAll)`; only `main()` consumes it.  A head with
**zero** labelled rows has no subset to measure, so `legLab` falls back to `legAll` there rather
than printing `nan` (empty `mean()`); `lab=0/dist=0` carries the meaning, and the docstring says so.
Both fields keep the file's original `int()`-floor convention on purpose — switching to `%.0f`
rounding during this fix made `item_id` read 22→23 and `mode` 10→11 against the recorded baseline,
which is exactly the kind of silent ±1 a reader misreads; the floor is now stated in the docstring.

`ABL_COV` line (field legend travels with the numbers, so a pasted excerpt is self-describing):

```python
            print("ABL_COV model=%s tier=%s [lab/dist/legLab(legAll)] %s%s%s"
                  % (name, tier,
                     " ".join("%s=%d/%d/leg%d(all%d)"
                              % (h, cov[h][0], cov[h][1], cov[h][2], cov[h][3])
                              for h in HEADS),
                     " DEGENERATE=" + degen if degen else "",
                     " SUBSET_DIFF=" + drift if drift else ""), flush=True)
```

**Minor 4 — degenerate heads are flagged.** `DEGENERATE=head:distN` for every head with
`dist <= 1`, on the same line as the number that misleads (`top5=1.000` beside `top1=0.000`).
Chose `DEGENERATE=` over the `*` suffix because the marker names its cause and survives a
line-alone paste; the `distN` is included so `dist 1` (collapse) never reads like `dist 0`
(no labels in this set).  Module docstring (`:14-34`) rewritten to define all four fields and both
markers — it no longer claims coverage is "over the whole validation set".

## F2. Commands run (from `C:\Projects\hsjj\ai`) and real output

1) Shipped scorer, both corpora, one run (exit 0, 5s + 1s):

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_abl_eval.py \
  --model nobal=runs/abl3/bc3_nobal_rfull.pt \
  --val fullcorpus=runs/commander_bc3.npz --val incorpus=runs/abl3/val_bc3.npz
```

```
ABL_VAL tier=fullcorpus path=C:\Projects\hsjj\ai\runs\commander_bc3.npz n=4090
ABL_VAL tier=incorpus path=C:\Projects\hsjj\ai\runs\abl3\val_bc3.npz n=456
ABL_MODEL model=nobal global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL model=nobal tier=fullcorpus n=4090 top1_mode=0.529 top1_group=0.964 top1_unit_slot=0.548 top1_target_slot=0.048 top1_target_cell=0.000 top1_item_id=0.282 top1_queue=0.565 top1_repeat=0.657 top5_unit_slot=0.966 top5_target_slot=0.191 top5_target_cell=1.000 top5_item_id=0.796
ABL_COV model=nobal tier=fullcorpus [lab/dist/legLab(legAll)] mode=4090/5/leg10(all10) group=4090/2/leg3(all3) unit_slot=146/19/leg20(all28) target_slot=2164/194/leg80(all74) target_cell=145/1/leg59(all37) item_id=1780/18/leg34(all22) queue=4090/4/leg3(all3) repeat=4090/2/leg4(all4) DEGENERATE=target_cell:dist1
ABL_CE model=nobal tier=fullcorpus ce_mode=1.046 ce_group=0.145 ce_unit_slot=2.403 ce_target_slot=4.975 ce_target_cell=4.119 ce_item_id=2.548 ce_queue=1.066 ce_repeat=0.623 (5s)
ABL_MIX model=nobal tier=fullcorpus collapse=1.000 label={'ATTACK': 0.529, 'PRODUCE': 0.262, 'BUILD': 0.173, 'SCOUT': 0.035, 'DEPLOY': 0.0} pred={'ATTACK': 1.0}
ABL_EVAL model=nobal tier=incorpus n=456 top1_mode=0.550 top1_group=1.000 top1_unit_slot=0.000 top1_target_slot=0.000 top1_target_cell=0.000 top1_item_id=0.278 top1_queue=0.550 top1_repeat=0.686 top5_unit_slot=0.000 top5_target_slot=0.020 top5_target_cell=0.000 top5_item_id=0.732
ABL_COV model=nobal tier=incorpus [lab/dist/legLab(legAll)] mode=456/3/leg10(all10) group=456/1/leg3(all3) unit_slot=0/0/leg37(all37) target_slot=251/76/leg100(all93) target_cell=0/0/leg26(all26) item_id=205/15/leg38(all30) queue=456/4/leg3(all3) repeat=456/2/leg4(all4) DEGENERATE=group:dist1,unit_slot:dist0,target_cell:dist0
ABL_CE model=nobal tier=incorpus ce_mode=0.989 ce_group=0.021 ce_unit_slot=0.000 ce_target_slot=5.946 ce_target_cell=0.000 ce_item_id=2.605 ce_queue=1.112 ce_repeat=0.661 (1s)
ABL_MIX model=nobal tier=incorpus collapse=1.000 label={'ATTACK': 0.55, 'PRODUCE': 0.257, 'BUILD': 0.193} pred={'ATTACK': 1.0}
```

* `145/1` **reproduces**, now as `target_cell=145/1/leg59(all37) DEGENERATE=target_cell:dist1`.
* Gate digits unchanged: `target_cell=145/1`, `target_slot=2164/194`, `unit_slot=146/19`,
  `top5_target_slot=0.191`, `top5_target_cell=1.000`.
* No `SUBSET_DIFF` on either tier — `outside_mask=0` confirmed independently (F3).
* Empty-label path still prints clean: `unit_slot=0/0/leg37(all37)`, `target_cell=0/0/leg26(all26)`,
  no `nan`, exit 0.

2) Synthetic `SUBSET_DIFF` proof (Important 1's failure mode, in-memory only — the npz file was
never written; `CommanderBCDatasetV2` was monkeypatched so the shipped `main()` print path ran):

```
python -c "... A.CommanderBCDatasetV2 = patched  # 300 target_cell labels, mask forced all-False
             sys.argv=[...,'--val','synthetic=runs/abl3/val_bc3.npz']; A.main()"
```

```
ABL_EVAL model=nobal tier=synthetic n=456 ... top1_target_cell=0.000 ... top5_target_cell=0.000 ...
ABL_COV model=nobal tier=synthetic [lab/dist/legLab(legAll)] mode=456/3/leg10(all10) group=456/1/leg3(all3) unit_slot=0/0/leg37(all37) target_slot=251/76/leg100(all93) target_cell=300/1/leg0(all9) item_id=205/15/leg38(all30) queue=456/4/leg3(all3) repeat=456/2/leg4(all4) DEGENERATE=group:dist1,unit_slot:dist0,target_cell:dist1 SUBSET_DIFF=target_cell(cov300/scored0)
```

That is the case the reviewer predicted for Tasks 2/#218/#91 (dense `target_cell` labels): the line
now says "coverage sees 300 labelled rows, the scores divided by 0" instead of leaving
`top5_target_cell=0.000` ambiguous.  `leg0` is correct there — the labelled rows genuinely have no
legal columns.

## F3. Re-baseline numbers for #218 / #219

Independent numpy read of both artifacts (bypassing the tool), exact means before rounding;
`outsideMask` = labelled rows whose label is not allowed by their own mask:

| head | tier | labelled | distinct | leg **before** (all rows, floor) | leg **after** = legLab (labelled rows, floor) | exact legAll → legLab | outsideMask |
|---|---|---|---|---|---|---|---|
| `target_cell` | fullcorpus | 145 | 1 | **37** | **59** | 37.4 → 59.2 | 0 |
| `item_id` | fullcorpus | 1780 | 18 | **22** | **34** | 22.7 → 34.9 | 0 |
| `unit_slot` | fullcorpus | 146 | 19 | **28** | **20** | 28.1 → 20.3 | 0 |
| `target_slot` | fullcorpus | 2164 | 194 | 74 | 80 | 74.8 → 80.2 | 0 |
| `mode`/`group`/`queue`/`repeat` | fullcorpus | 4090 | 5/2/4/2 | 10/3/3/4 | 10/3/3/4 | unchanged (every row labelled) | 0 |
| `target_cell` | incorpus | 0 | 0 | 26 | 26 (fallback) | 26.1 → n/a | 0 |
| `unit_slot` | incorpus | 0 | 0 | 37 | 37 (fallback) | 37.3 → n/a | 0 |
| `target_slot` | incorpus | 251 | 76 | 93 | 100 | 93.6 → 100.5 | 0 |
| `item_id` | incorpus | 205 | 15 | 30 | 38 | 30.5 → 39.0 | 0 |
| `mode`/`group`/`queue`/`repeat` | incorpus | 456 | 3/1/4/2 | 10/3/3/4 | 10/3/3/4 | unchanged | 0 |

The three numbers the reviewer quoted reproduce exactly (37.4/59.2, 22.7/34.9, 28.1/20.3).
**Continuity claim for the controller:** the parenthetical `legAll` equals the old `leg` field in
all 16 head×tier cells (37, 22, 28, 74, 10, 3, 3, 4 / 26, 37, 93, 30, 10, 3, 3, 4), so §8's recorded
baselines stay readable — a historical `target_cell=145/1/leg37` is today's
`target_cell=145/1/leg59(all37)`.  What changes when judging TOP5 is the width: read `leg59` for
`top5_target_cell`, `leg80` for `top5_target_slot`, `leg20` for `top5_unit_slot`, `leg34` for
`top5_item_id` (fullcorpus).

## F4. Files touched / not touched

* Touched: `C:\Projects\hsjj\ai\runs\_abl_eval.py` only (docstring `:14-34`; cov block `:81-103`;
  one return key + comment `:140-146`; `ABL_COV` print `:192-209`).
* Not touched: `runs/_ablation.sh`, `runs/_abl3_recipe.sh`, `env/*.py`, `docs/*`.  No CLI flag, no
  output file, `ABL_EVAL`/`ABL_CE`/`ABL_MIX` formats unchanged (so `_abl3_recipe.sh:88`'s field
  parsing of `ABL_EVAL` is unaffected).
* Artifacts verified read-only: `md5sum runs/commander_bc3.npz` = `b4f8e6a31494c67931939811668356bb`
  before and after all runs; `runs/abl3/val_bc3.npz` = `44c43fd385a60824b1b3f55697e98797`, size
  830211 and mtime `Oct 22 22:50` unchanged after the synthetic in-memory run.
* No git command run (not a repository).

## F5. Self-review of the fix diff

* Name audit of `score()` after the change: new locals `has_lab`, `cols`, `leg_all`, `leg_lab`,
  existing `vals`/`labelled` kept; `legal` is still the batch accumulator dict, `lab` still the
  per-batch tensor — `has_lab` was chosen over `lb` precisely because `lb`/`lab` read as one name.
  `main()` gains `scored`, `degen`, `drift`; none collide with `name`/`tier`/`cov`/`h`.  Return dict
  now has `cov`, `scored` and the pre-existing `labelled` (= mode's scored rows, ABL_EVAL's `n=`);
  a two-line comment at `:142-145` states that distinction so nobody reads `labelled` as coverage.
* Cost: one boolean-index copy of the labelled rows per head outside the loop (145×4096 bool for
  `target_cell`); measured wall time 5s on `commander_bc3.npz` and 1s on `val_bc3.npz` (was 4s/1s
  before the fix — same order, the extra second is run-to-run noise on the GPU path, not a loop
  change: nothing was added inside the batch loop).
* `dist <= 1` intentionally includes `dist == 0`; `DEGENERATE=head:dist0` therefore means "this set
  has no supervision for this head" and `dist1` "collapse".  Both are printed with the count, so the
  two cases never merge.
* YAGNI: no per-head `scored` column in the normal (agreeing) case, no new tier, no flag to widen
  the marker, no rounding change.
* Style: `%`-formatting, `flush=True`, one line per head set, all new lines ≤79 columns (the four
  remaining >79 lines — `:4`, `:5`, `:56`, `:149` — are pre-existing).

## F6. Concerns after the fix

1. **Important 3 is now more load-bearing.** `DEGENERATE`/`SUBSET_DIFF` live only on `ABL_COV`, and
   `runs/_ablation.sh:79,186,193,195` still greps `^ABL_(VAL|EVAL|CE|MIX)` — so the roll-up Task 5
   pastes into `docs/route-2026.md` will contain the misleading `top5_target_cell=1.000` **without**
   the flag that explains it.  Controller-owned; the grep alternation needs `COV` added there.
2. Any reader comparing this fix's log against §8's `leg37` baseline must know the third field is now
   `leg59(all37)`.  §8's lines are left as printed (historical record); F3 is the re-baseline table.
3. `DEGENERATE=group:dist1,unit_slot:dist0,target_cell:dist0` on the `val_bc3` tier is expected, not
   a regression — that split has one `group` value and zero `target_cell`/`unit_slot` labels (R11).
   It does mean Phase C's `incorpus` arm will print a 3-head DEGENERATE list every run; if that gets
   mistaken for a model defect, the fix is the stratified split (Task 4/5), not the marker.
4. `legLab` is the labelled rows' mask width, so a corpus whose dense labels sit outside their masks
   prints a *small* `legLab` alongside a large `legAll` (synthetic: `leg0(all9)`).  That pair is the
   signature of the bug #91 must not ship; `SUBSET_DIFF` is the trigger to look for it.
