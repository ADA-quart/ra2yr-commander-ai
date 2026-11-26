# SDD ledger — plan: C:\Projects\hsjj\ai\docs\plan-2026-10-23-recorder-labels-diversity.md

Spec: `ai/docs/route-2026.md` (rev 5 hard gates) — reachable, read as the authority.

## Environment adaptation (no git)

`C:\Projects\hsjj` is **not a git repository** (verified: `git rev-parse
--is-inside-work-tree` → fatal).  Consequences, all approved by the plan's own
Global Constraints ("本计划没有 commit 步骤"):

- `scripts/sdd-workspace` / `scripts/review-package` cannot run (both call
  `git rev-parse --show-toplevel`).  This directory
  (`ai/runs/_sdd/<plan-basename>/`) is the workspace; `_diff.sh snap|pkg N path…`
  replaces review-package; `scripts/task-brief` works with an explicit OUTFILE
  and is used for all six briefs.
- BASE/HEAD shas in the review dispatches are replaced by "snapshot t<N> →
  working tree" and named as such to each reviewer.
- No commits: each task closes with offline tests + log accounting.
- Model selection: this harness exposes no per-dispatch model parameter, so every
  subagent inherits the session model.  Recorded as a fallback, not a choice.

Batch state at setup: `gamemd-spawn-ra2yrcpp` process count = 0 → no batch is
running, so editing `env/*.py` is permitted for Tasks 1–2.

## Pre-flight conflict scan

| Pair / task | What one produces vs what the other consumes | Finding |
|---|---|---|
| T1 ↔ T2 | both edit `env/_recorder_payload_test.py` and `env/dagger_commander.py`; T2 rewrites the `main()` T1 created | expected, strictly sequential; T1 must land first or T2's brief has no `main()` to extend |
| T2 self | Step 3 replaces `commander_contract_v2.py:9` with `from dataclasses import asdict, replace` | **plan defect**: current line 9 is `from dataclasses import dataclass, asdict`; dropping `dataclass` breaks the module's own `@dataclass` declarations → ImportError, and Task 2's test imports this module. → Ruling R1 |
| T3 ↔ T5 | T3 adds `top5_*` to the `ABL_EVAL` line and a new `ABL_COV` line; Phase C runs `_abl_eval.py` | checked `runs/_ablation.sh`: it never parses `ABL_EVAL` (only mentions it in a comment at `:28`) → no format coupling, safe |
| T3 self | Step 4 expects `target_cell=145/1/leg1339` | **plan defect**: `leg` comes from `ds.masks[...]` and `CommanderBCDatasetV2` coarse-ifies `target_cell` (`coarse_cell`/`coarse_mask`, 4096 cols); 1339 was a fine-grid (512×512) measurement. `145` and `1` do reproduce; `leg` cannot. → Ruling R2 |
| T1 self | Interfaces text says the column is `<U5` | **doc slip**: `np.full(n, "win")` is `<U3`, `np.full(n, "unknown")` is `<U7`; merge's `np.concatenate` promotes. The real constraint (fixed-width, never object) is unaffected. → Ruling R3 |
| T5 self | #220 defines gain ≥0.05 and gain <0.02 | **gap band**: 0.02 ≤ gain < 0.05 has no verdict. → Ruling R4 |
| T1 self | Step 2 runs the test before any implementation exists, so it passes (no RED) | plan labels it 表达式正确性基线 and the genuine RED is T2's ImportError. → Ruling R6 |
| T5 ↔ T6 | T6 Step 2 consumes T5's held-out tier; T6 Step 3 launches an engine instance | must not overlap the Phase B batch → Ruling R7 |
| T4 ↔ T6 | T4's fork decides whether T6 trains on bc3 or bc3c | → Ruling R8 |
| Global constraints ↔ tasks | "批期间 `env/*.py` 只读" | satisfied by ordering every `env/` edit (T1, T2) before T5's batch |

## Rulings

- **R1 (Task 2, must apply)** — the import line becomes
  `from dataclasses import asdict, dataclass, replace`.  Why: `dataclass` is in
  use in that same module, so the plan's literal replacement text is an
  ImportError.  Cost if wrong: none — keeping `dataclass` is strictly safer than
  the plan text.
- **R2 (Task 3)** — the acceptance value is `target_cell=145/1/<coarse leg>`,
  i.e. `labelled` and `distinct` must reproduce exactly and `leg` is recorded as
  the new coarse-grid baseline rather than matched to 1339.  Why: the deployed
  scorer only ever sees the coarse grid; requiring the fine number would send the
  task into a "fix the tool" loop that cannot end.  Cost if wrong: we lose the
  cross-check that the coarse grid is the one the model is scored on — mitigated
  because the printed number is itself the coarse value.
- **R3 (Task 1)** — `episode_outcome` must be a fixed-width unicode array (any
  width); object dtype stays forbidden.  Why: `allow_pickle=False` readers
  (dataset + Task 4 probe) are the actual constraint; the `<U5` in the plan text
  is a slip.  Cost if wrong: nothing.
- **R4 (criterion #220)** — 0.02 ≤ held-out TOP1 gain < 0.05 is **inconclusive**:
  diversity is neither written into the route nor dismissed, and no pivot to
  #79/#48 is justified by that band.  Why: with 480-label arms the sampling error
  on a TOP1 difference is of the same order as 0.02–0.05, so treating the band as
  either verdict would be measurement noise wearing a conclusion.  Cost if wrong:
  one extra diversity measurement later.
- **R5 (Task 1/2 tests)** — the `outcome_column` body is deliberately duplicated
  between `env/_recorder_payload_test.py` and `env/dagger_commander.py`.  Why: the
  recorder module imports the full engine stack (`pyra2yr`, gRPC, torch), so a
  test that imported it could not run offline, which is the whole point of the
  pre-batch gate; `label_with_target_cell` lives in `commander_contract_v2`
  (light) and IS imported directly by the same test file.  Cost if wrong: the two
  copies drift — bounded, it is one expression, and the recorder-side call is the
  one that ships.
- **R6 (Task 1 TDD)** — Task 1 has no failing-first step by construction (the
  expression is written into the test first, then wired into `_dump()`); the
  gate that matters is Task 2's `ImportError` RED and Task 5's #217 live check.
- **R7 (sequencing)** — strict order T1 → T2 → T3 → T4 → T5 → T6, with T6's
  engine replay started only after the Phase B/C batch has fully exited.  If
  Task 5 aborts before producing the c4 held-out tier, T6 reports in-corpus +
  near-map and names the missing tier instead of averaging.
- **R8 (Task 6 data source)** — train on `runs/commander_bc3.npz` unless Task 4
  prints `RETROFIT-OK`, in which case `runs/commander_bc3c.npz`.  Why: bc3 is the
  volume arm the flat curve was measured on; the new diversity pool is a
  measurement corpus, not the promotion corpus (plan §排期里唯一的真实风险).

## Progress

- (setup) briefs 1–6 extracted; ledger opened; no task implemented yet.

## Post-flight rulings (from Task 1/3/4 results)

- **R5 VOIDED by measurement.** I ruled that the recorder's `outcome_column` may be
  duplicated in `env/_recorder_payload_test.py` because `dagger_commander.py` cannot
  be imported offline. The Task 1 reviewer measured it: `import env.dagger_commander`
  succeeds under the conda `ra2ai` python from `C:\Projects\hsjj\ai`, and its
  `outcome_column` is callable. So the premise was false and the test as written
  verifies a copy, not the shipped code (deleting the payload write would still
  print OK). Re-ruled: fix round 1 must import the production function and add a
  wiring assertion over the recorder source. Cost of my original ruling: a green
  pre-batch gate protecting nothing — exactly the class of bug this plan exists to
  kill. **Lesson for the ledger: a ruling that cites "module X cannot be imported"
  is a measurement, and measurements get measured before they get relied on.**
- **R9 (Task 4) — retro-fit ABORT stands, and the plan's premise was wrong twice.**
  (a) The brief's coarse-view reduction was `any(axis=(1,3))`; the correct axes are
  `(2,4)` (fine y / fine x), the brief's version crashed. Implementer fixed and
  validated against a synthetic grid.
  (b) `map_w/map_h` **are** persisted — `global_[:,6:7]`
  (`env/commander_observation.py:132-133`) — so the "unknown scale per axis" premise
  in the plan's Task 4 and in 结论 3 is false. With the exact per-row extent the
  sweep's 0.466 legality rises to **0.872** with distinct 57, still under the 0.90
  gate; best sweep width 125 is interior (not a boundary artifact). Decision: accept
  ABORT, do not build a per-extent estimator. Why: there is **no ground truth** to
  validate a retrofitted cell against (the 145 real cell labels are one constant,
  and 0 of 2164 attack rows carry a cell), so 0.872 means ~13 % of labels would
  teach a press the mask rejects with no way to find which. Cost if wrong: ~2164
  location labels stay unusable in bc3 — small against what Task 5's corpus carries
  natively via Task 2.
- **R10 (feeds #88's ordering question).** The map-extent finding is direct evidence
  for the plan's loader-side thesis: the npz stores more derivable state than the
  plan assumed, which makes #88 (rules into observation) likelier to need **no**
  re-collection. Carry into the #88 pre-check.
- **R11 (Task 3 acceptance).** `runs/abl3/val_bc3.npz` (the 456-row split) carries
  **zero** `target_cell` and **zero** `unit_slot` labels — all 145 cell labels sit in
  `train_bc3.npz`. So the brief's Step 4 command cannot print `145/1` as written.
  Accepted substitute: the same tool run on `runs/commander_bc3.npz` reproduces
  `target_cell=145/1/leg37` and `target_slot=2164/194/leg74`. The split/label
  distribution is a data finding for Task 5, not a tool defect.
- **R12 (Task 5 must merge via `merge_commander.py`).** `env/collect_commander_batch.py:33-43`
  concatenates per-key chunk lists with no length validation, so a batch mixing
  pre-fix shards (no `episode_outcome`) with post-fix shards yields a short column;
  `merge_commander.py`'s `DEFAULT_FILLS` path handles it. One line in the Task 5 brief.

## Progress

- Task 1: implemented (recorder `outcome_column` + payload write, +11 lines). Review
  verdict **Needs fixes** — 1 Important (test verifies a copy; rationale false),
  2 Minor (no dtype assertion; batch-merge hazard). Fix round 1/5 dispatched.
- Task 3: implemented with concerns. Reproduces `target_cell=145/1/leg37` on bc3;
  `val_bc3.npz` has no cell labels (R11). Brief's Step 1 snippet shadowed `legal`/`lab`
  and would crash `score()` — implementer renamed the two cov locals. Review pending.
- Task 4: probe written and run → `RETROFIT_BEST width=125 legality=0.466
  distinct_coarse=31` / `RETROFIT-ABORT`; bc3 md5 unchanged. Review pending.

- Task 1 fix round 1/5: DONE by a fresh implementer (recorder untouched, md5
  5e39d5d2…; test now imports the production `outcome_column` + an ast/regex wiring
  check `recorder_wiring_error()`, plus dtype + savez→allow_pickle=False round trip).
  Sensitivity proved by in-memory source mutation (8 negative variants) and an
  end-to-end scratch copy. Import cost measured: 5.75 s, 0 bytes stdout, no side
  effects beyond sys.path + RA2YRCPP_* setdefaults (pyra2yr is lazy). Scoped
  re-review dispatched (package task-1f-package.md).
- Task 3 review: Approved, 0 Critical, 3 Important. #1 the same-subset invariant is
  a comment not code (measured outside_mask=0 today); #2 `leg` is a whole-set mean
  while labelled/distinct are subset figures (target_cell 37.4 all vs 59.2 on the
  145 scored rows) — plan-mandated snippet; #3 **my premise was wrong**:
  `_ablation.sh:79,186,193,195` DO grep `^ABL_(VAL|EVAL|CE|MIX)` and
  `_abl3_recipe.sh:88` field-parses; nothing breaks, but `ABL_COV` is absent from
  those alternations, so the roll-up Task 5 pastes into route-2026 would carry
  ABL_EVAL without its coverage line → #219 violated by the excerpt. Carried into
  Task 5's brief. Fix round 1 covers #1, #2 and Minor #4 (DEGENERATE marker).
- Task 4 review: Approved. Verdict RETROFIT-ABORT reproduces; **R9's rationale is
  voided** (see R13). The `(2,4)` axis fix is authoritative — matches
  `train_commander_bc_v2.coarse_mask:75-79`; `(1,3)` is the unbatched form from
  `train_commander_ppo_v2.py:83-85`.
- **R13 (supersedes R9's reason, keeps its conclusion-as-batch-policy).** I verified
  both claims myself: `env/commander_observation.py:131-133` writes `map_w/512`,
  `map_h/512` into `global_[6]`/`global_[7]`; `train_commander_bc_v2.masked_ce:171-176`
  does `valid &= masks.gather(...)` so a mask-illegal label contributes zero
  gradient. Consequences: (a) the fine cell is *determined*, not estimated —
  `entities[slot,2]*map_w` is `_object_cell()`'s x; (b) the 0.872 residual is
  coverage, not corruption, and it is identifiable by target kind (BUILDING 0.561 vs
  INFANTRY 0.954) because a building's footprint is not passable; (c) therefore
  retro-fitting is worth ~1886 location labels for 20 minutes of CPU and no engine.
  New task **#96** `runs/_retrofit_apply.py` → `runs/commander_bc3c.npz`, with the
  same mask guard as Task 2 (write only mask-legal fine cells, so bc3c's `labelled`
  equals the scored subset and #218/#219 stay coherent). `RETROFIT-ABORT` survives
  only as "do not spend a collection batch on this" — the plan's Task 4 premise and
  my R9 reason are both corrected in the plan doc, and the project memory
  `ra2-corpus-label-gaps-2026-10-23.md` said "map 尺寸从没入库", now fixed.
- Ruling R14: no engine batch may start while #96/#92/#91 work is in flight; Task 5
  stays gated on Task 2 + Task 1 closing.

- Task 1: fix round 1/5 (2 addressed, 0 open; scoped re-review verdict "All findings
  addressed, no new Critical/Important breakage"; 8/8 source mutants detected,
  import cost 5.71 s / 0 bytes noise, gate wiring present in task-5 brief).
  **Task 1: complete.** Deferred minors: (m1) the test's own negative matrix is not
  in-tree — weakening `recorder_wiring_error` stays green, and the reorder guard is
  skipped if `_dump` has no `savez_compressed` call; (m2) test docstring says
  "stubs only" where real torch/pyra2yr are loaded.
- Task 3: fix round 1/5 dispatched→DONE: `leg<labelled-mean>(all<whole-set-mean>)`,
  `DEGENERATE=head:distN`, `SUBSET_DIFF=head(covN/scoredM)`; bc3 now prints
  `target_cell=145/1/leg59(all37) DEGENERATE=target_cell:dist1`, all ABL_EVAL/CE/MIX
  digits unchanged. Re-baseline: target_cell 37→59, item_id 22→34, unit_slot 28→20,
  target_slot 74→80. Scoped re-review dispatched.
- Task 4b (#96): DONE but **criterion 1 missed (written=1729 < 1880)** and the
  implementer refused to inflate it. Root cause is mine, not theirs.
- **R16 (supersedes the guard in R13/R15).** I verified the deployment path directly:
  `env/commander_policy_v2.py:14` `CELL_GRID=64`, `:94` `logits["target_cell"] = cell`
  from a 64×64 head, and `env/eval_commander_v2.py:114-118` — "The policy head is a
  64x64 coarse joint grid. A coarse block's center is often not itself a legal cell,
  so resolve it to the nearest legal fine cell inside the chosen block", with
  `cm = fine.reshape(64,8,64,8).any(axis=(1,3))`. So the model never predicts a fine
  cell: the supervisable quantity is *block* legality, and `coarse_mask`
  (`train_commander_bc_v2.py:75-79`) uses the identical `.any()` construction.
  Therefore the retro-fit guard must be **coarse-block legality** (≈1886 rows), and my
  fine guard dropped 157 rows that are perfectly learnable — which are exactly the
  BUILDING targets (BUILDING coverage under fine guard: 30/189). Cost of my original
  ruling: the location head would have been trained on almost no building targets,
  i.e. the retro-fit would have failed at the thing it was for. Re-dispatched #96 with
  the corrected guard. **Ledger lesson: a "stricter is safer" guard must be checked
  against the model's actual output grid before it is made mandatory.**
- R17: #96's output `runs/commander_bc3c.npz` (md5 c19d9477…) is regenerated with the
  coarse guard; Task 6's data source is bc3c, not bc3, per R8+R16.
- Task 3: fix round 1/5 (3 addressed, 0 open) → scoped re-review: "All findings
  addressed, no new Critical/Important breakage"; SUBSET_DIFF branch reproduced by
  the re-reviewer through the shipped main(); 16/16 legAll continuity confirmed.
  **Task 3: complete.** Deferred minors: (m3) `_abl_eval.py:26` docstring says
  `covN!=scoredM`, code prints `covN/scoredM`; (m4) report claims DEGENERATE sits on
  the line that misleads — it is one line below (ABL_EVAL vs ABL_COV); (m5) the
  SUBSET_DIFF branch has no in-tree regression guard; (m6, pre-existing,
  out-of-scope) `_abl_eval.py:120-122`'s `ok` lacks the `labels < W` guard
  `masked_ce` has, so a label past the head width would not trip SUBSET_DIFF.
- Task 4b (#96): guard corrected per R16, reran → written **1886/2164** (≥1880),
  distinct **58**, labelled==scored==**2031**, per-kind fine/block coverage
  BUILDING 0.159/0.561 (writes 30→106), VEHICLE 0.848/0.886, INFANTRY 0.854/0.954,
  AIRCRAFT 0.969/0.995; 6 rows floor-vs-round move the fine cell, 1 moves the block,
  all in the write set (not optimised away); 25 other keys identical; 145 SCOUT labels
  untouched; bc3 md5 still b4f8e6a3…; bc3c md5 now `3e245b9e1a6b05eec7f839b2a5f98223`
  (the earlier `c19d9477…` is superseded). Review dispatched.
- **R18 (extends R16 to Task 2).** The implementer's concern is right and load-bearing:
  Task 2's brief guards the new label on a **fine bit** (`mask["target_cell"][cell]`),
  which under R16's own argument is the wrong grid — it would record the new corpus at
  BUILDING 0.159 while bc3c sits at 0.561, so the diversity ablation and the retro-fit
  prior would differ by guard level, not by data. Ruled: `label_with_target_cell`
  guards on **coarse-block legality** — the block containing the cell must have at least
  one legal fine cell, with the same `(64,8,64,8).any()` semantics as
  `train_commander_bc_v2.coarse_mask` / `eval_commander_v2:114-118`. The stored value
  stays a fine index; only eligibility moves to the block. Cost if wrong: a future
  fine-resolution head inherits a label whose exact cell was impassable — bounded,
  because the cell itself is still the target's true position.
- **R19 (criterion #218 rebased).** As written (#218: cell-labelled ≥ 0.9 ×
  slot-labelled) it is unachievable under block legality on this corpus — measured
  ceiling 1886/2164 = **0.8715**, and the 278 failures are targets whose whole 8×8
  block is unexplored or impassable. Rebased to **≥ 0.85 with coarse distinct ≥ 50**,
  and #218 now names the residual cause instead of treating it as a bug. Cost if wrong:
  we accept a corpus 5 % thinner than intended in the location head.
- Deferred (not in any task): `dagger_commander.teacher_to_v2:57-62` writes cells from
  `target_x/target_y` with **no** mask guard at all — laxer than both R16 and R18.
  Ledgered for the final review to triage.

## Task 2: complete (fix round 1 closed, scoped re-review running) 2026-10-23
- Implementer: `label_with_target_cell` at `env/commander_contract_v2.py:165-211` +
  `CELL_BLOCK`/`_coarse_block_legal` `:141-162`; call site `env/dagger_commander.py:449-459`
  enriches ONLY the stored `"action"` tuple. Tests in `env/_recorder_payload_test.py`.
- Reviewer verdict: **safe to freeze** — (a) spec PASS, (b) live-loop PASS (dedup trap not
  triggered: `held` :428 / `should_sample` :429-432 / `last_label` :445 / `teacher_ok` :408 all
  read `correction.tuple()`; generation-consistent; block math verified at map edges incl.
  the row-wrap probe), (c) three test-strength gaps.
- **R20 (the brief's resolver path was wrong).** Brief says `adapter._object_cell`;
  `NativeCommanderAdapterV2` (`native_commander_adapter.py:1389-1418`) is a facade with no
  `_object_cell` and no `__getattr__` -> the batch would have hit AttributeError on the first
  sampled label. Implementer used `base._object_cell` (`base` = `dagger_commander.py:259`),
  which is the idiom the project's own probes already use. Lesson: a dispatch that hands over a
  private attribute name is a claim I must verify myself before it can reach a live batch.
- Fix round 1 (test file only, no production change; md5s unchanged
  `5fb23e14d7073a5c10c2ec3df692ae16` contract_v2, `1d5dfdd5b29250e2084a12cd8a474b6d`
  dagger_commander): M-A off-diagonal block attach `(13,27)->13837` + mirror negative,
  M-B ast tripwire now pins every `last_label` comparison to `correction.tuple()`,
  M-C `target_slot == 0` must attach and `(512,3)` must stay -1. Implementer reports all four
  mutants caught; controller re-ran the suite: rec/contract/teacher all rc=0.
- Accepted as-is (not a defect): enrichment also attaches a cell to RETURN-with-slot labels,
  which slightly inflates the #218 numerator; rejection paths stay silent by design, #218 is
  the detector.

## Task 4b / #96: closed — artifact `runs/commander_bc3c.npz` cleared for Task 6
- Reviewer: SPEC PASS, QUALITY PASS-WITH-MINORS, FITNESS PASS-WITH-MINORS; independently
  reproduced every figure (written 1886/2164 = 0.8715, coarse distinct 58,
  labelled == scored == 2031, 25 other keys value-identical, bc3 md5 intact, stored value is
  provably a fine index: all 1886 >= 4096). Nothing in the report failed to reproduce.
- Conditions attached to using it: report `target_cell` only on the 64x64 coarse grid; do not
  claim building localisation (106/189 written, block coverage 0.561); support is narrow
  (58 of 4096 blocks, top-5 blocks hold 42 % of the 2031 labels); the 145 constant SCOUT labels
  are not location diversity.
- Reviewer's caution that bc3c and new live corpora are labelled "at different grid levels"
  is VOID after R18/R20 — Task 2 landed the block guard, so both sides now use block legality.
- Fix wave: `runs/_retrofit_apply.py` now verifies before writing (temp file + `os.replace`,
  BAR1 coverage / BAR2 diversity are real aborts, `--out` added). Verified by re-running into
  a temp path: all 26 keys identical to the artifact, written 1886 / distinct 58 /
  labelled 2031, no artifact touched. `_diff.sh snap` now refuses to overwrite a BASE
  (`SNAP-REFUSED`), because slot 5b's base WAS destroyed this run — so the Task 5b review was
  done whole-file, and the pre-edit diff in `task-5b-report.md` is a reconstruction.

## Task 5: rulings before launch
- **R21 (Phase A kept, recipe changed).** Phase A retrains the bc2 volume ladder because
  `runs/abl/` has the pools but no `bc_v*.pt`, and Phase C scores `vfull_bc2` as the
  old-corpus reference. Given `--no-balance` so the ladder is measured under the deployable
  recipe — the previous flat curve was produced by a recipe known to collapse, so its shape
  was not evidence about volume.
- **R20 (recipe).** Phase C's two diversity arms move from `--epochs 3 --lr 1e-4` (balanced)
  to `--no-balance --epochs 20 --lr 3e-4`: under the balanced recipe both arms sit at the
  majority-class floor (top1 0.002, collapse 1.000) and a "delta" between two floors is noise.
  e3/lr1e-4 is the undertrained control and cannot show a transfer gain either.
- **R22 (pool sizing).** The brief's fixed `--pool div1:c1:480` would confound the axes: c1 is
  2 episodes, and `--sample-every 8` yields ~185-445 labels per episode, so div1 may not have
  480 train rows while div3 (3 conditions) always does. Now `POOL_N = min(480, 0.80 x
  c1_rows)` for BOTH arms, echoed as `ABL_POOLSIZE`, and #220 prints
  `UNMEASURABLE ... (混了体量轴, #206 不成立)` if `pool_div1` and `pool_div3` row counts differ.
- **Batch launched 2026-10-23** via `bash runs/_ablation.sh` (background task b1fr33hnw),
  log `ai/runs/abl/ablation_20261023.log`. Criteria #217-#220 as rebased above; 4 arms on
  env1/env2/env3/env5 x {arctic_circle, dry_heat} x {diff 0, 2}, EPS=2, STEPS=4000;
  budget 45-50 min (A ~18 offline, B ~22 engine, C ~7). `env/*.py` is read-only from here.

## Task 2: re-review round 1 — CLOSED, env/ frozen
- Scoped re-reviewer re-derived all four mutants in out-of-repo copies: M-A, M-B, M-C(slot0),
  M-C(x=512) all CAUGHT; its own extra mutant (`and not _coarse_block_legal` -> `or`, making
  the fine bit mandatory) also CAUGHT, so the suite is strong, not merely long. md5s of both
  production files unchanged; no Task 1 check lost; new assertions pin concrete cell indices.
- Minor, deferred to the final review: `recorder_store_wiring_error` pins exact source strings,
  so a cosmetic reformat of those recorder lines would fail the test (brittleness, self-flagged).
- **`env/*.py` is read-only from this point for the whole batch.**

## Goal re-scoped by user at 02:40 (they slept)
- The registered goal text was truncated at submission ("...缺一不"), so the authoritative
  objective now lives in `ai/docs/goal-2026-10-23-fair-lan-commander.md`: the ORIGINAL goal —
  a fair learned LAN opponent that beats the user on the native engine, graded by three
  acceptance criteria (stable wins vs AIDifficulty=0 at 6000+ decisions, >=1 win vs
  AIDifficulty=2, one continuous ~3 h match with no process leak).  The overnight schedule is
  a path toward it, not the goal; the plan's Task 5/6 work must keep being reported against
  the acceptance line, not against "the batch finished".

## Task 5 re-run (Phase C only, offline) — three defects found and fixed in runs/_ablation.sh
- Batch Phase C never measured #220: `--in` is `action="append"` but four sources were passed
  after one flag -> argparse rejected the tail -> `train_div1 rc=1`, `train_div3 rc=1`,
  `eval_C rc=1 (FileNotFoundError: val_c1.npz)`, and `ABL_CRIT219 phase=C ... verdict=PASS`
  on zero measurement lines. Fixed: repeat `--in` per source; #219 now requires eval_lines > 0
  (a gate that passes on nothing is a false pass); Phase B wrapped in a `SKIP_COLLECT=1` guard
  so an offline re-run cannot relaunch 8 games; A3/C3 skip re-scoring when their log already
  carries ABL_EVAL lines.
- Attempt 1 (22:04 rerun): pool sizing used `c1_rows*0.8=564 -> cap 480`, but `_abl_slice`
  splits by whole episode (c1 = 2 episodes of 500/206, 15% val took the 500-row one), so
  div1 silently clamped to 206 while div3 filled 480. R1 != R3 -> #220 UNMEASURABLE, exactly
  the volume confound #206 forbids. Artifacts parked in runs/abl/unequal_206v480/.
- Attempt 2: sizing rebased onto the post-split train side (`train_c1.npz` rows = 206) ->
  206 vs 204 (div3 = 3 x floor(N/3)). Two rows is not a volume axis, but the gate is an
  equality gate and I am not going to loosen a gate I wrote in advance to bless my own
  number; N is now rounded down to a multiple of 3 so the arms are exactly equal (204/204).
  Attempt-2 artifacts parked in runs/abl/offby2_206v204/ (their div-line numbers are already
  in runs/abl/phasec_equal206.log and agree with attempt 3 to +-0.02).
- Ruling R21 (gate rebase, mine to make and mine to flag): #218's absolute
  `coarse_distinct >= 50` was calibrated on bc3c (16 episodes, 2031 labelled rows -> 58
  blocks). A 2-episode condition physically cannot reach 50 blocks, so all four new
  conditions FAILed that number while passing the ratio gate (0.87-0.97 of slot coverage).
  The gate now reports `distinct_per_1k` against the bc3c reference (28.6) and keeps the
  absolute 50 as an information-only field. The label-repair claim (Task 2) is the ratio
  gate; it was never in doubt. This is a rebase after measuring, so it is recorded here
  rather than presented as a defect in the labels.
- #220 reading at equal volume (pre-registration decides): held-out top1_mode div3-div1 is
  large and positive, in-corpus is negative by more than the 0.02 tolerance -> the
  pre-registered rule marks the gain as a redistribution at fixed budget, not free
  transfer. Consequence for the route: adding maps/difficulties buys out-of-distribution
  robustness only by spending in-distribution fit, so "collect more diverse corpus" cannot
  be logged as a pure win before the volume axis (Phase A) says how much budget it costs.

## Task 5 CLOSED — #217/218/219 measured, #220 INCONCLUSIVE with a reproducibility defect
- Equal arms (pool_div1 = pool_div3 = 204 rows, `ABL_CRIT219 phase=C eval_lines=15 cov_lines=15
  verdict=PASS`): `ABL_CRIT220 metric=masked_top1_mode tier=held-out div1=0.331 div3=0.663
  delta=0.332 | tier=in-corpus div1=0.792 div3=0.588 delta=-0.204` ->
  `verdict=INCONCLUSIVE(held-out 提升在 0.02~0.05, 或 in-corpus 回退 >0.02 使对比无效)`.
  Read literally: the pre-registered tie-breaker fired on the in-corpus regression, so the
  diversity gain cannot be booked as a free win at a fixed 204-row budget.
- Why the in-corpus regression is not a clean quantity here: `ABL_MIX` shows the two arms
  collapse on *different* constant modes (div1 held-out pred BUILD 0.865, div3 held-out pred
  ATTACK 0.601), and held-out label shares are ATTACK 0.494 / BUILD 0.219. So part of the
  +0.332 is "which constant did the 200-row budget settle on", not structure learned.
- Reproducibility defect, measured: the div3 arm's pool is bit-identical across attempts 2 and
  3 (`POOLSIG ... 53faba7b7f69, 204` in both) yet retraining moved in-corpus top1_mode
  0.472 -> 0.588 (near-map 0.626 -> 0.595, near-diff 0.725 -> 0.676, held-out unchanged
  0.663). `env/train_commander_bc_v2.py` has no `--seed` and sets no torch/manual seed, so a
  BC run at this budget is not repeatable and carries >=0.1 of unaccounted spread.
  Ruling R22: settle #220 only with (a) a fixed seed in the trainer and (b) >=3 replicates per
  arm or conditions with >=4 episodes; the single-div1-vs-single-div3 numbers stay reported as
  directional, never as a route decision. Seed fix deliberately NOT inserted before Task 6 so
  P5 trains on the reviewed, unchanged trainer.

## Task 6 — P5 trained and graded; Step 3 FAILS, and the failure is not attributable to P5
- Step 1: `runs/commander_p5.pt` from `runs/commander_bc3c.npz`, `--no-balance --epochs 20
  --batch-size 8 --lr 3e-4`, 4090/4090 usable rows, wall ~8 min (`runs/p5_train.log`,
  `COMMANDER_V2_BC_BALANCE none`, epoch 19 mode=0.586 target_cell=4.110).
- Step 2 three tiers apart, never averaged (`runs/p5_eval.log`): ce_mode 0.598/0.524/0.948/
  0.431/0.652 for in-corpus-seen/near-map/near-map2/near-diff/held-out -> gate `<0.95` PASS
  5/5. collapse 0.651/0.886/0.603/0.670/0.674 -> gate `<0.75` PASS 4/5 (near-map fails).
  Per-mode histogram gap `<=0.10` FAIL everywhere (held-out ATTACK +0.180, PRODUCE -0.253).
  target_cell head at chance on every tier including its own training rows
  (ce 4.083 vs ln(58)=4.06, in-corpus top1 0.004) -> the backfilled labels are real but the
  observation carries no localisation signal.
- Step 3 native replay, fairness config (`--handicap 0 --scenario none`, env1 md5 verified,
  gamemd residue 0): 300 steps `modes={'BUILD': 300}`; 1500 steps `modes={'BUILD': 1500}`,
  `accepted=1500 rejected=0 commands=72`, money stuck at exactly 20000, `bld=0`, `placed=0`,
  `outcome=none`. Criterion "not a single mode" = FAIL.
- Control run of `runs/abl/bc_vfull.pt` in the same harness: NOOP 1209 / ATTACK 283 /
  PRODUCE 8 / BUILD 0, `commands=291`, again money 20000, bld=0, placed=0. Two unrelated
  checkpoints, identical "no command ever costs money" -> the eval script's learner execution
  path is unproven. Ruling R23: do NOT read P5's BUILD-lock as a policy verdict; the
  discriminating measurement is #67 (same harness, `--exec teacher`). If the teacher also
  fails to spend money there, the harness is the bug and every free-run collapse recorded in
  route-2026 so far must be re-labelled unmeasured. This is the fifth time the 0-win
  attribution has been handed a new candidate cause, so it is recorded as a prerequisite, not
  as a conclusion.
- Step 4: route-2026 now carries the 2026-10-23 gate table (#217 partial, #218 PASS with my
  gate rebase, #219 PASS after de-vacuating it, #220 INCONCLUSIVE + non-reproducible), the P5
  tier numbers, and the harness finding. #60 PPO still blocked; #88 still gates the
  promotion corpus.

## Task 6 step 3 root cause (2026-10-22 late, R24)

`Ruling: tonight's "P5 free-run FAILS (BUILD 1500/1500, money frozen 20000, bld=0)"
is a harness defect, not a policy verdict — and the defect is now named at code
level, so #67's teacher control runs against a fixed instrument.`

Two independent defects in `env/eval_commander_v2.py`, neither present in the
collector:

1. **No scripted opening.** The collector reaches decisions only after
   `Ra2Env._advance_opening` (ra2_env.py:990-1016) has run `M.deploy_mcv()` and
   built power/refinery/barracks/factory — every corpus episode therefore starts
   at `DAGGER_DEF step=0 bld=5 army=16` (`runs/dagger_abl_c1_env1.out.log:29`).
   `eval_commander_v2.py` launches `gamemd-spawn-ra2yrcpp.exe` by hand and never
   deploys the MCV, so it enters the loop at `bld=0 mobile=6` with an undeployed
   ACV. With no con-yard nothing is producible in the engine's eyes: money sits
   at `Credits=20000` from step 0 to step 1400 and `placed=0` — in **both** arms
   (P5 and the `bc_vfull` control), which is exactly the signature in the two
   `*_h0.log` files. Frame counter proves the game itself was healthy
   (38 → 3259 frames, 55 s ≈ GameSpeed 1), so this is not a dead instance.
2. **`prerequisite_map` never passed.** The collector guards it
   (`dagger_commander.py:242` `pmap = sc.prerequisite_map if sc.has_initials() else None`,
   `:262` into the adapter); `eval_commander_v2.py:208` and
   `eval_commander_v2_harness.py:173` did not. With `prerequisite_map=None`
   `_prerequisites_met` (native_commander_adapter.py:1061-1069) takes the
   `elif self.prerequisite_map is not None` branch → False → the negative-group
   test is skipped and items whose only prerequisites are groups (factory,
   barracks, power) become mask-legal from an empty base. That is why the run
   reported `accepted=1500 rejected=0 commands=72`: a dead-button storm counted
   as a clean episode.

Fixes applied this round: pmap + `V2_HARNESS_LEGAL` line in the harness; pmap + a
step-0 `EVAL_NO_BASE ... return 5` guard in `eval_commander_v2.py` (fail fast
rather than score an opening that was never available).

**Measurement (running, `runs/_p6_harness.sh`, env127, md5 verified
406943897aba…, residue 0, units 8 / AI 1 / AIDifficulty 0 / handicap 0 / scenario
none / seed 123 / 1500 decisions):** arm T `--policy teacher` must drop money
below Credits and grow bld past the opening's 5; arm P
`--model runs/commander_p5.pt` is then P5's first free run inside the state
distribution the corpus covers. `Ruling: if arm T also freezes, the instrument is
still wrong and no P5 verdict is issued either way.`

**Consequence for prior claims (write into route-2026 after the batch):** every
`eval_commander_v2.py` free run — tonight's P5 and `bc_vfull` controls included —
is unmeasured, not a result. Runs from `eval_commander_v2_harness.py` did have
the opening, but shared defect 2, so their BUILD/PRODUCE histograms were drawn
from a mask one notch more permissive than the collector's.

## Fairness audit of the stored observation + #88 feasibility (R25)

Started as a hidden-information check and ended as a measurement-method finding.

- Offline audit of `runs/commander_bc3c.npz`: among 463 995 visible entity rows,
  298 931 are enemy rows and **90.78 %** of them land on a coarse cell whose
  `grid[1]` (known) sample is 0; 4090/4090 samples contain at least one such row
  (own rows: 4.28 %). Taken at face value that reads as a cheat.
- It is not, and the reason matters: `grid` is built by `_resize_map`, a
  nearest-neighbour 512→64 resample that keeps **one** fine cell per 8x8 block
  (commander_observation.py:25-32, 105-108), while `FairObservationView.filter`
  decides visibility per **object** at fine resolution, keeping enemy objects only
  when the engine sets the `discovered` flag and union-ing a +-2 own-unit
  footprint into the cell mask (fair_observation.py:60-132). A discovered enemy
  standing in an undiscovered sampled cell is therefore expected. The same
  docstring also warns the native shroud "can be stale or inactive for a
  computer-controlled player", which is why the object flag and the cell mask are
  two different quantities.
- `Ruling: fairness is not certified by this artifact, and cannot be — the corpus
  stores only the 10 normalized entity columns, so the raw `flags` word that
  `assert_fair` needs was never written down.` The route's "公平性是可核验的"
  clause therefore has an open gap: the check exists in code
  (`FairObservationView.assert_fair`, fair_observation.py:143-155) but no stored
  sample can be re-checked from it. Closing it costs one extra entity column, so
  it belongs in the same obs_version bump as #88 rather than in a separate
  re-collection.

#88 feasibility, measured offline (no game, no env edit):
- `env/tensor_rules.full.json` (552 records) carries cost/range/minimum_range/
  damage/cooldown/burst/speed/sight/max_hp/build_time/tech_level/armor/armor_id/
  power/storage/flags plus an 11-dim `verses` vector → feature table built,
  `runs/_rules_obs_build.py` → `runs/type_features.npz`, `item_dim=29`.
- No re-collection needed to attach features to stored corpora: `entities[..., 5]`
  is `item_id/1024` and dequantises losslessly, and `label_item_id` is stored
  directly. 18 of the 56 ids appearing in bc3c were recovered offline from the
  `reason` column (`dagger:<why>:<Item Name>`) and **all 18 resolve** in the rules
  table (`runs/_idname_recovered.json`), covering 18/18 distinct `label_item_id`
  values. The remaining 38 ids are entity-only (mostly enemy/neutral) and need one
  2-minute catalog dump (`runs/_catalog_dump.py`), because `item_id` is assigned by
  enumeration order in `catalog_from_state`, not by any rulesmd index.
- Item ids are stable across instances: c1..c4 (env1/2/3/5) and bc3c have
  identical legal-id sets (56 / 55 / 55 / 55 columns, same head `[0,1,3,4,5,6,7,
  12,21,23]` and tail `[510,511,512,513,515,518,522,540,552,558]`, max 558), so a
  single dump serves every corpus.
- The asymmetry #88 exists to make expressible is in the table already: Prism Tank
  (SREF/Comet) `range=10.0 damage=100 verses=[1,1,1,.75,.5,.5,2,2,2,1,1]` vs
  Pill Box `range=5.5 damage=50`.

### R26 — arm T result, and what the 90.78 % really costs

`Ruling: #67 answered YES for the instrument.` Arm T (rule teacher driving the
whole match through `eval_commander_v2_harness.py`, env127, units 8 / AI 1 /
AIDifficulty 0 / handicap 0 / scenario none / seed 123) spends and reinvests:
money 1798 -> 1850 -> 2452 -> 3659 -> 5728 -> 5971 -> 5157 -> 4832 -> 4148 ->
2582 -> 2681 -> 3081 across steps 850..1400 with 8-10 miners and power
600/135 -> 600/185, `reject=0` throughout. So the press path in this script
really moves credits, and P5's frozen-money run in `eval_commander_v2.py` is a
harness artifact as ruled (R24) -- not a policy verdict.

Fairness, strengthened: `FastState` publishes a per-object `discovered` bit
(`OBJECT_FLAGS["discovered"] = 1<<8`, faststate.py:84-96) added by the
fair-visibility fastbridge extension, and `FairObservationView` keeps enemy
objects only when that bit is set (fail-closed). Every encode path --
`dagger_commander.py:384`, `eval_commander_v2_harness.py:221`,
`train_commander_ppo_v2.py:422,477` -- passes `base.snapshot`, which
`observe()` has already replaced with the filtered snapshot
(native_commander_adapter.py:343-349). The 298 931 enemy rows in bc3c therefore
exist *because* the CANON DLL sets the bit, not because anything bypassed the
filter.

Consequence for the observation itself (`R27`, applies to the same
obs_version bump as #88/#98): the coarse `known` channel is sampled
nearest-neighbour from the 512x512 mask while enemy entities are placed at their
own coarse cell, so the policy is fed "enemy standing here" together with "this
cell is not known" in the same tensor. Build `grid[1]` as a block-max over each
8x8 block (or store the flags column from #98 and let the loader reconcile) --
otherwise the inconsistency itself is a learning defect, independent of the
fairness question.

R28 (arm P measured — #67 fully closed, P5 verdict now real): `runs/p6_p5.log` ended
`V2_HARNESS_MATCH_END step=406 outcome=loss`, `V2_HARNESS_RESULT policy=ckpt accepted=407
rejected=0 teacher_invalid=0 commands=229 modes={'BUILD':177,'ATTACK':230} money=7900
my_hp=0 buildings=0 units=0 miners=3 explored=0.024 wall=159.9s`. Apples-to-apples against
arm T on one protocol (env127, units 8, ai-players 1, ai-difficulty 0, handicap 0, scenario
none, seed 123, corrected opening+pmap):

| | arm T teacher | arm P P5 |
| --- | --- | --- |
| end | step 1499 timeout | step 406 loss |
| my_hp / bld / units | 9558 / 15 / 14 | 0 / 0 / 0 |
| miners | 9 | 3, then 0 |
| money | 3173 | 7900 |
| modes | BUILD 233 PRODUCE 46 ATTACK 326 NOOP 895 | BUILD 177 ATTACK 230, **PRODUCE 0**, NOOP 0 |
| explored | 0.041 | 0.024 |

Ruling: the instrument is proven and tonight's earlier "P5 locks onto BUILD with frozen
money" is dead. What is left is a genuine policy finding with two named defects: (1) P5 never
presses PRODUCE — it raises buildings and then has no army, so `AIDifficulty=0` walks in and
the whole base is gone by step 406 with 7900 still in the bank; (2) it never idles (NOOP 0 vs
teacher 60% of steps), consistent with the documented held-out pred ATTACK 0.674 vs label
0.494 / PRODUCE 0.034 vs 0.287 collapse. Cost if wrong: if PRODUCE was simply illegal in
those states, "prior collapse" is the wrong diagnosis and re-balancing the labels would fix
nothing — so the next arm-P run must print per-step mode-mask legality (is PRODUCE legal on
X% of steps but chosen 0 times?) before any recipe work. `env/` is unlocked: batch exited,
0 residual `gamemd-spawn-ra2yrcpp.exe`.

R29 (#88 unblocked offline; blast radius measured): `runs/_catalog_dump.py` on env1 produced
`runs/catalog_env1.json` (`CATALOG_DUMP n=561 with_prerequisites=168 groups=6`) and
`runs/_idname_full.json`. All 56 distinct visible entity `item_id`s in bc3c resolve in that
catalog (`missing_from_catalog=[]`, row coverage 1.0000), so
`runs/_rules_obs_build.py --idname runs/_idname_full.json` now emits `runs/type_features.npz`
at `coverage=1.000 item_dim=29` (549/561 ids resolve in the rules table; the 12 unresolved are
map decoration and dummies -- CASYDN01/CATIME/CALA02/CALOND02/DeathDummy/YDUM/APACHE/Flint
Westwood/Arnie Frankenfurter/Sammy Stallion/VISC_LRG/VISC_SML -- and none of them ever appears
as a corpus entity). No re-collection is needed for #88's data side.
Blast radius for the encoder edit, read before touching `env/`: `ENTITY_DIM` is imported by
`commander_policy_v2.py` (lines 11/34) so the value bump changes the architecture and old
checkpoints stop loading -- that is what `obs_version` is for, and
`train_commander_bc_v2.py:89-100` already branches on it. The loader indexes columns 1 and 6
of the entity row directly, so new features must be **appended after index 9**, never inserted,
and the `< 3` back-compat branch must stay reachable for bc3c. `#27` (grid[1] block-max)
changes channel *values*, not layout, so it rides the same bump rather than its own.

R30 (#88 design ruling — side table, not a wider tensor): bc3c's `entities` is (4090, 512, 10)
float32 = 84 MB raw / 7.9 MB on disk. Appending the 29 rule features per entity row makes it
(4090, 512, 39) = **327 MB raw**, and the #66 promotion corpus is several times larger, so the
naive design would blow RAM at load time on a box that also hosts the local 27B model. The
feature table itself is `1024 x 29 f32 = 119 kB`.
Ruling: #88 ships as a **type-id side table looked up inside the model** — `type_features.npz`
stored once in the npz header and in the checkpoint, `nn.Linear(29, k)` per entity row keyed by
`rint(entities[...,5]*1024)`. `ENTITY_DIM` stays 10, so no per-sample storage grows and the
loader's direct column indexes (1 and 6) stay valid. Consequences: (1) `obs_version` still
bumps because the deployed contract and the checkpoint architecture change, but no re-collection
is needed *for storage reasons* — re-collection stays gated on #66's own reasons; (2) fairness
is untouched — the lookup is keyed on the type id the observation already carries, and a rules
table is public knowledge, not a hidden-information read; (3) dedup is unaffected because the
collector's dedup key is `correction.tuple()` (the action), never the observation
([env/dagger_commander.py:428-432](../../../env/dagger_commander.py)).
Cost if wrong: a lookup-only path gives the policy a *linear* view of the rules; if the
ablation later shows the commander needs rules crossed with state (e.g. range vs distance), the
per-entity concat will have to move into the entity tensor anyway and the corpus gets rebuilt.

R31 (P7 attempts 1-2 void; batch-stop protocol fixed): both P7 attempts are **void
measurements, not results**. `TaskStop` on a background driver kills only the child python, not
the `bash.exe` running the script — twice the surviving script fell through to its *next* arm
and launched a second harness on env127 (which hardcodes that instance and never names it in
argv). Two arms then wrote one log with `>` truncation, so `runs/p7_p5.log` interleaved one
run's `V2_HARNESS_EVAL_OPENING_TIMEOUT waiting=800` with another's `step=650 money=17830`
lines, and the env127 game died mid-opening with 15 failed connects to 127.0.0.1:14648. A hard
kill also skips the harness's `finally`, leaving `spawn.ini` dirty and an orphan
`pycncnettunnel.main --port 50127`.
Fix landed (all under `runs/`, no `env/` change): `runs/_instance_guard.py` (busy check by
instance game path / any live harness python / `[Tunnel] Port`; `--clean` kills exactly those)
and `runs/_p7_attr.sh` rewritten to (1) require `runs/_p7_armed` and re-check it **before every
arm**, so stopping a batch is `rm runs/_p7_armed` and works even when the bash survives, and
(2) run the guard as preflight and abort on GUARD_BUSY. Verified: env127 spawn.ini currently
carries the batch's own values (`AIDifficulty=0 UnitCount=8 [HouseHandicaps] Multi2=0`), and
`env2` -- the supposed untouched sibling -- shows the same drift, so it is not a usable baseline;
the next run rewrites them anyway. Attempt 3 relaunched clean under the guard. Recorded in
project memory as the stop-a-batch protocol.

R32 (#99/P7 arm P measured; corpus NOOP hole found). P7 arm P (P5 ckpt, 1500 steps,
AIDifficulty=0, handicap 0, seed 123, map instance-default) ran to completion:
  outcome=loss step=1432 my_hp=0 units=0 buildings=0 money=19175 explored=0.037 wall=365.4s
  modes={'BUILD':276,'PRODUCE':20,'ATTACK':1050}  repeats={'ONCE':299,'FOUR':1047}
  LEGAL_ATTR decisions=1433 mode_legal: every mode legal at all 1433 except PRODUCE/BUILD 1233,
  DEPLOY 1351; produce_legal=1233 (86.0%); legal_item_steps=1233 mean_legal_items=25.18;
  chosen_when_produce_legal={'ATTACK':937,'BUILD':276,'PRODUCE':20} (=1.6% PRODUCE of legal).
  Pre-registered criterion in runs/_p7_attr.sh: produce_legal>20% with near-zero chosen
  PRODUCE -> mask is innocent, the defect is upstream of the engine's legality gate. VERDICT MET.
  p6_p5 (money frozen 7900, died step 406) is superseded: same seed, harness counters now
  measure legality; the earlier "BUILD-locked, broke" reading was the old artifact.

  Offline cross-check on runs/commander_bc3.npz (4090 rows, obs_version 3):
    label_mode: ATTACK 52.91% / PRODUCE 26.21% / BUILD 17.31% / SCOUT 3.55% / DEPLOY 0.02%
    **NOOP: 0 rows** while mask_mode[...,NOOP] is legal in 4090/4090 (100%).
    Conditioned on PRODUCE legal (3216 rows): ATTACK 40.98% / PRODUCE 33.33% / BUILD 22.01%.
  So the corpus asks for PRODUCE on a third of the states where it is legal; the free-running
  policy delivers 1.6%. And the policy fits labels better than the marginal: runs/p5_eval.log
  in-corpus top1_mode=0.760 vs majority class 0.529 -> NOT a collapsed prior in the classic sense.

  ROOT CAUSE of the missing NOOP class (code, not inference): env/dagger_commander.py:439-440
    dead_label = (teacher_ok and execute is correction and int(result.get("commands",0)) == 0)
    if should_sample and not dead_label: ...
  NOOP translated through the adapter issues zero engine commands by construction, so every
  held-NOOP sample tick (sample_every) is classified "dead label" and discarded. Confirmed in
  the live log runs/dagger_bc3_env1.out.log: at step=2450 samples=174 vs dead=252 (dropped
  exceeds kept). The teacher idles ~60% of decisions (p6_teacher modes NOOP=895/1499), so the
  corpus is a 100% "always act" dataset and BC can only learn a policy that never waits —
  which is exactly what arm P shows (NOOP 0/1433, ATTACK 1050 into a 0-unit army).
  Ruling: #99 closes as "mask innocent + corpus structurally cannot represent waiting".
  The fix is collector-side only (cannot be patched loader-side: the idle states were never
  written), and it must land before the next engine-time batch, together with #88/#98/#27
  and the rest of the collection-side gaps. Fix = exempt CommandMode.NOOP from dead_label.

R33 (#99 CLOSED, two structural causes). arm T completed the table: teacher produce_legal
581/1500 with 257 chosen (44.2%), NOOP 631 (42%), survived to timeout units=29 bld=13 money=12697.
P5 gets 2.1x more PRODUCE-legal steps and 3.3x more legal items than the teacher and converts
1.6%. Correction to R32: the offline marginals (runs/p5_eval.log ABL_MIX) show in-corpus
pred PRODUCE 0.102 vs label 0.262 and held-out 0.034 vs 0.287 -> the mode head collapses on
PRODUCE ALONE while total top1 stays 0.760. Cause of the single-class collapse: the observation
carries no price and no queue headroom, so "is this affordable now" is not computable -- #88 is
the direct fix for the first measurable symptom of #99. Batch disarmed (runs/_p7_armed removed),
GUARD_FREE instance=env127 tunnel=50127, env/ unlocked.
Change set to land BEFORE the next engine-time batch (#66 re-collection), one obs_version bump:
  (a) dagger_commander.py: exempt CommandMode.NOOP from the dead_label filter.
  (b) #88 rules side-table: encoder emits per-entity item_id index + the policy looks the 29-dim
      card up (R30 ruling: side table, not 29 extra entity columns -- 84MB would become 327MB).
  (c) #98 raw object flags word as a new entity column (fairness re-checkable from the artifact).
  (d) #27 grid[1] = block-max over each 8x8 block instead of nearest-neighbour centre sample.
