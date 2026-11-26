# Task #96 (plan Task 4b) — bc3 ATTACK cell 精确回填 → `commander_bc3c.npz`

Status: **DONE, with one acceptance bar missed and a documented reason** (criterion 1:
`written = 1729` vs the bar `>= 1880`). The shortfall is not a derivation error — it is
the spec's own fine-grid mask guard. Evidence below (§5).

> **SUPERSEDED 2026-10-23 — see §7.** The controller verified that the guard level
> mandated by the spec was wrong (the deployed cell head is a 64x64 *coarse* map), so
> the `written = 1729` "miss" was a criterion error, not an implementation error. §1–§6
> are left as the first-pass record; §7 is the R16 rerun with the corrected guard.

Deliverables:
- `C:\Projects\hsjj\ai\runs\_retrofit_apply.py` (new, 295 lines, single file: build + verify)
- `C:\Projects\hsjj\ai\runs\commander_bc3c.npz` (new, 7.53 MB, `np.savez_compressed`)
- `C:\Projects\hsjj\ai\runs\commander_bc3.npz` — **untouched**, md5 still
  `b4f8e6a31494c67931939811668356bb`

## 1. The six acceptance numbers

| # | criterion | measured | verdict |
|---|-----------|----------|---------|
| 1 | `written >= 1880` | **1729** of 2164 candidates (fine-mask guard) | **MISS** — see §5; the coarse-guard level gives exactly 1886 |
| 2 | `distinct(coarse_cell(label_target_cell >= 0)) >= 50` | **52** (1729 written cells → 51 distinct coarse blocks, + the pre-existing SCOUT block) | PASS (thin) |
| 3 | self-consistency + error budget | **2164/2164** candidates satisfy `fx <= entities*map_w < fx+1` (and same for y), `outside_float32_eps = 0`, `max_resid_beyond_half_cell = 0.000e+00`; boundary-adjacent rows: **floor-vs-round fine-cell differs on 6, coarse block differs on 1**; 11 rows within 1e-3 lepton of a cell edge, 13 within the float32 reconstruction tolerance | PASS (budget reported, not resolved) |
| 4 | nothing else changes | 25 other keys: shape + dtype + values element-wise identical (floats compared with equal NaN counts); `label_target_cell` differing elements = **1729 = written**; key set identical | PASS |
| 5 | bc3 stays byte-identical | md5 after the run = **`b4f8e6a31494c67931939811668356bb`** (matches) | PASS |
| 6 | `CommanderBCDatasetV2(runs/commander_bc3c.npz)` loads, `obs_version == [3]` | loads, rows=4090, `obs_version=3` (the `obs_version < 3` recompute branch is not tripped); dataset's own post-coarse view: `labelled=1874`, `distinct=52`, `slot_labelled=2164`, `scored_in_coarse_mask=1874/1874` | PASS |

`labelled = 1729 written + 145 pre-existing = 1874` — every one of them is fine-mask
legal in its own row, so bc3c's coverage count and scored count agree (that was the
point of R13/R15).

## 2. Command + real output

```
$ cd C:\Projects\hsjj\ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe runs/_retrofit_apply.py
RETROFIT rows=4090 extent_w=[(122, 2037), (238, 2053)] extent_h=[(122, 2037), (238, 2053)] max_quantise_err=0.000e+00
RETROFIT candidates=2164 pre_existing_cells=145
RETROFIT candidate_modes=[(2, 2164)] (ATTACK=2) max_slot=218 table=512
RETROFIT derived_cells=2164 outside_own_extent=0
RETROFIT fine_legality=0.7990 legal=1729 of 2164
RETROFIT kind=BUILDING(1) n=189 fine=0.159
RETROFIT kind=INFANTRY(2) n=130 fine=0.854
RETROFIT kind=VEHICLE(3) n=1651 fine=0.848
RETROFIT kind=AIRCRAFT(4) n=194 fine=0.969
RETROFIT coarse_mask_legality=0.8715 legal=1886  (reference only)
RETROFIT kind=BUILDING(1) coarse=0.561
RETROFIT kind=INFANTRY(2) coarse=0.954
RETROFIT kind=VEHICLE(3) coarse=0.886
RETROFIT kind=AIRCRAFT(4) coarse=0.995
RETROFIT budget floor_vs_round_fine=6 coarse=1 within_1e-3_lepton_of_cell_edge=11 within_float32_tol=13
RETROFIT roundtrip in_cell=2164/2164 outside_float32_eps=0 max_resid_beyond_half_cell=0.000e+00
RETROFIT written=1729 kept_illegal=435
RETROFIT wrote=C:\Projects\hsjj\ai\runs\commander_bc3c.npz size_mb=7.53
RETROFIT bc3_md5=b4f8e6a31494c67931939811668356bb
CHECK4 other_keys_identical=25 label_target_cell_diff=1729 written=1729
CHECK1 written=1729 (bar >=1880)
CHECK2 distinct_coarse_after_load=52 labelled=1874 (bar distinct>=50)
CHECK3 roundtrip_in_cell=2164/2164 outside_float32_eps=0 budget_fine_diff=6 budget_coarse_diff=1
CHECK6 dataset loaded rows=4090 obs_version=3 labelled=1874 distinct=52 slot_labelled=2164
CHECK6 dataset_scored_in_coarse_mask=1874 of labelled=1874
RETROFIT_DONE written=1729 distinct_coarse=52 labelled=1874
```
wall clock 47.8 s (compression is the bulk of it).

Independent re-check of the produced file (separate one-off invocation, not a new file):

```
$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -c "... bc3c invariants ..."
VERIFY all_labelled_cells_fine_legal=1874/1874
VERIFY illegal_after 0
VERIFY written_rows=1729 per_extent [(122, 948), (238, 781)]
VERIFY distinct_fine_written=570 x_range=[17,85] y_range=[15,223]
VERIFY distinct_coarse_written=51 top_block_count=202   # 202 = labels piled in the single busiest coarse block
VERIFY written_per_kind [(1, 30), (2, 111), (3, 1400), (4, 188)]
md5 bc3  b4f8e6a31494c67931939811668356bb
md5 bc3c c19d9477a69802322d60d528dc418f0b
```

Legality split by map (checked because a wrong extent for one of the two maps would
show up here): 122-cell map 948/1089 = 0.871, 238-cell map 781/1075 = 0.727. Both are
healthy; a wrong extent would collapse to ~0 (the deliberate wrong-test — swapped
`x*512+y` indexing — gives 0.018).

## 3. Transform as implemented

Per row, from `global_` (`env/commander_observation.py:131-133`) and `entities`
(`:71-83`), with the exact integer semantics of `native_commander_adapter._object_cell:483-486`:

```python
w = rint(global_[row, 6] * 512.0); h = rint(global_[row, 7] * 512.0)   # 122 / 238 only
x_lep = float64(entities[row, slot, 2]) * (w * 256.0)
y_lep = float64(entities[row, slot, 3]) * (h * 256.0)
fx = x_lep.astype(int64) // 256          # int() then //256 — truncation, never rounding
fy = y_lep.astype(int64) // 256
fine = fy * 512 + fx                     # FINE index, never coarse
write iff mask_target_cell[row, fine] > 0 and old label_target_cell[row] < 0
```

Derived-extent quantisation error is exactly `0.0` (122/512 and 238/512 are both
representable in float32), so the extent is read out without loss. Guards in the script
block (rather than adapt) on: missing keys, shape/dtype drift, non-ATTACK rows carrying
a slot, slot outside the stored entity table, dead (`entity_mask` false) slots, derived
cells outside the row's own extent, key-set/value drift on write, and `obs_version != 3`.
All guards passed on this corpus: 2164/2164 candidates are `label_mode == 2` (ATTACK),
max slot 218 < table 512, every candidate slot is a live entity row, 0 cells outside the
own extent.

## 4. Self-review findings

- **Integer semantics**: verified `floor(floor(u*256)/256) == floor(u)` for the non-negative
  coordinates here, so `int(...)//256` on the reconstructed leptons is the same function
  the adapter applies to the raw `uint32` — no rounding introduced. The encoder's
  `min(..., 1.0)` clamp would be the only way to break that, and 0 candidates are
  clamped (`outside_own_extent = 0`, and `x < w`, `y < h` hold for all 2164).
- **Mask guard**: applied at the fine level exactly as ruled (and as Task 2's
  `label_with_target_cell` does for new recordings: `flat[cell]` on the fine mask).
  The coarse `any()`-block view was computed for reporting only and never used to write.
- **Never overwrite existing cells**: candidates are `slot >= 0 & old < 0`; the 145 SCOUT
  rows (all `label_mode == 8`, all value 7231) are absent from the write set and the
  element-diff count (1729) equals `written`, which is the proof they are untouched.
- **Everything else untouched**: 25 keys re-read from both files and compared
  element-wise; `np.savez_compressed` is the only re-encoding, so values are identical
  while bytes on disk obviously are not (new file).
- **Index convention validated against ground truth**, not just against the code: the 145
  pre-existing cells (7231 = `14*512+63`) are fine-mask legal in **145/145** rows, while
  the swapped convention `x*512+y` is legal on only 0.018 of the candidates.
- Memory: the 1.07 GB `mask_target_cell` is read once and only the candidate rows' bits
  are gathered (chunked at 256 rows); the coarse reference view is the only row-subset
  copy and is `del`'d. Peak stays well inside the box (64 GB, ~50 GB free).
- Style/lines: no flake8 in the env; I checked 79-column compliance manually and
  `py_compile` passes.

## 5. Where reality differed from the spec (read this before judging criterion 1)

The spec pins two things that are mutually inconsistent by 157 rows:

1. the **guard** — "legal in that row's own `mask_target_cell` (the fine-grid mask)", and
2. the **bar** — `written >= 1880`, "expected roughly 1886 of 2164".

1886 is the **coarse**-mask number, not the fine one. Proof, from the same gather:

| target kind | spec/reviewer figure | my **coarse** (`any`-in-block) figure | my **fine** figure |
|---|---|---|---|
| BUILDING (1) | 0.561 | **0.561** | 0.159 |
| VEHICLE (3) | 0.886 | **0.886** | 0.848 |
| INFANTRY (2) | 0.954 | **0.954** | 0.854 |
| AIRCRAFT (4) | 0.995 | **0.995** | 0.969 |
| overall | → 1886 | **0.8715 → 1886** | 0.7990 → **1729** |

The per-kind numbers quoted in R13/progress.md (and "the 0.872 residual is coverage")
are bit-for-bit the coarse-block test, so the 1886/≥1880 expectation inherits a coarse
level while R13/R15 mandates the fine bit. I followed the **ruling** (fine guard) because
it is the binding behavioural rule and it matches what the recorder now writes; I did
**not** adapt the transform or the guard to hit the number.

What the extra 157 rows are: cells whose own fine bit is blocked/unexplored but whose
8-cell block contains at least one legal cell. Training would in fact *score* them
(`coarse_mask` uses `any()`, so `masked_ce`'s `valid &= masks.gather(...)` passes), but
their label points at an impassable or unseen cell — a building's own footprint — which
is exactly the bad coordinate the location head should not be taught. Consequence:
bc3c has 1729 written cells and all 1874 labelled cells are fine-legal, so
`labelled == scored` at both levels (1874/1874).

Also: `written` covers BUILDING only 30/189 (16%), i.e. the deployed actor is effectively
untrained on "attack that building's position" — worse than the ruling assumed, for the
same reason (building footprints are not passable). If the controller wants building
targets labelled, the honest fix is `_passable_near` (nearest legal cell to the object),
which is a *different* semantic than "the target object's cell" and was explicitly out of
scope here.

Error-budget note (criterion 3, not resolved either way): 6 candidates where
floor-vs-round on the reconstructed lepton coordinate would change the **fine** cell
(all 6 in y, 0 in x), 1 where it would also change the **coarse** block. The reviewer's
"~9 of 2164 within 1e-3 of a block edge" is the same phenomenon estimated from the
float32 error budget (~4e-3 lepton, `eps * 238 * 256`); measured here it is 11 rows within
1e-3 lepton of a *cell* edge and 13 within the float32 tolerance, of which 6 actually move
the fine cell and 1 the coarse block. These 6/1 are kept as the stated error budget, not
silently optimised.

Nothing else in the file layout differs from the spec: `entities` is `(4090, 512, 10)`
(`max_entities = 512`, not the contract's 4096 slots — max observed target slot is 218, so
no candidate is truncated out of the observation table); `mask_target_cell` is
`(4090, 262144)` int8; `label_target_cell` is int64 and stays int64; no `episode_outcome`
/ `episode_return` keys exist in bc3 (the loader defaults them to `unknown`/NaN, which is
pre-existing behaviour, unchanged by this task).

## 6. Not done (out of scope by instruction)

No training, no `_ablation.sh`/`runs/_abl_eval.py` change, no `env/*.py` change, no engine
batch, no git. `runs/_retrofit_probe.py` left as-is with its `RETROFIT-ABORT` verdict
(that verdict now only means "do not spend a collection batch on this").

---

## 7. FIX REPORT — R16 guard level (rerun, 2026-10-23)

Status: **DONE, all six criteria measured PASS.** One thing changed: the write guard
moved from "the fine bit is set" to "the coarse 8x8 block containing the fine cell is
legal". The transform (the derived fine cell), the candidate set, the never-overwrite
rule, `allow_pickle=False` and the output path are unchanged.

### 7.1 Why the guard level was wrong (independently re-verified, not taken on faith)

* `env/commander_policy_v2.py:14` `CELL_GRID = 64`; the policy's `target_cell` logits are
  a 64x64 = 4096-way head, so the model never emits a fine cell.
* `env/eval_commander_v2.py:118-138`, verbatim: *"The policy head is a 64x64 coarse joint
  grid.  A coarse block's center is often not itself a legal cell, so resolve it to the
  nearest legal fine cell inside the chosen block"* — and the code builds the block view
  with `cm = fine.reshape(64, 8, 64, 8).any(axis=(1, 3))`, then picks the legal fine cell
  nearest the block centre inside the chosen block. Deployment therefore *only* needs the
  block to be legal; the fine cell is re-derived downstream.
* `env/train_commander_bc_v2.py:75-79` `coarse_mask` builds the training mask with the
  identical `.any(axis=(2, 4))`, and `:109-116` coarse-ifies `label_target_cell` with
  `coarse_cell` on read. So the quantity supervision actually scores is block legality,
  and `masked_ce:170-180`'s `valid &= masks.gather(...)` gathers the **coarse** mask.
* The accepted probe `runs/_retrofit_probe.py:33-35` already used the same coarse `any()`
  reduction — which is why its legality figure (0.872) never matched the fine guard.

Consequence of the old level: 157 perfectly learnable ATTACK rows were dropped, and they
were the biased subset — BUILDING coverage 0.159 fine vs 0.561 block, because a building's
own footprint is not passable while its 8-cell block nearly always is.

### 7.2 Diff to `runs/_retrofit_apply.py` (only file changed besides the output)

1. Docstring: the guard bullet no longer claims fine-cell legality is the criterion; it now
   states the block-legality rule (R16) with the three code citations above, keeps the
   "label stays a FINE index" bullet, and drops the stale claim that the guard matches
   `label_with_target_cell` (that function does not exist in `env/` yet — it is only in the
   Task 2 brief, and the brief specifies a **fine-bit** check; see §7.6 concern).
2. Guard block: `cm` (coarse-ified candidate-row mask) is computed first and
   `legal = cm[idx, coarse_idx]` is the **write** guard; the fine-bit gather is retained,
   now named `fine_legal` and marked "(reference only)", and per-kind output prints
   `fine=` and `block=` side by side instead of two separate sweeps.
3. Error budget: added `written_of_fine_diff` / `written_of_coarse_diff` so the 6/1 budget
   cannot silently move with the guard.
4. `kept_illegal` → `kept_block_illegal`; added
   `CHECK6 coherence_labelled_eq_scored=` and a `blocked()` abort if labelled != scored.

No change to the derivation, the write set definition (`slot >= 0 & old < 0`), the
element-diff guard, the `np.savez_compressed` output, or memory handling — the coarse
gather `mk[cand]` (2164 x 262144 int8, ~568 MB) was already the first pass's peak, since it
computed the coarse view for reporting too. 79-column compliance re-checked (0 lines over
79), `py_compile` OK.

### 7.3 Command + real output

```
$ cd C:\Projects\hsjj\ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe runs/_retrofit_apply.py
RETROFIT rows=4090 extent_w=[(122, 2037), (238, 2053)] extent_h=[(122, 2037), (238, 2053)] max_quantise_err=0.000e+00
RETROFIT candidates=2164 pre_existing_cells=145
RETROFIT candidate_modes=[(2, 2164)] (ATTACK=2) max_slot=218 table=512
RETROFIT derived_cells=2164 outside_own_extent=0
RETROFIT block_legality=0.8715 legal=1886 of 2164  (R16 write guard)
RETROFIT fine_legality=0.7990 legal=1729  (reference only)
RETROFIT kind=BUILDING(1) n=189 fine=0.159 block=0.561
RETROFIT kind=INFANTRY(2) n=130 fine=0.854 block=0.954
RETROFIT kind=VEHICLE(3) n=1651 fine=0.848 block=0.886
RETROFIT kind=AIRCRAFT(4) n=194 fine=0.969 block=0.995
RETROFIT budget floor_vs_round_fine=6 coarse=1 written_of_fine_diff=6 written_of_coarse_diff=1 within_1e-3_lepton_of_cell_edge=11 within_float32_tol=13
RETROFIT roundtrip in_cell=2164/2164 outside_float32_eps=0 max_resid_beyond_half_cell=0.000e+00
RETROFIT written=1886 kept_block_illegal=278
RETROFIT wrote=C:\Projects\hsjj\ai\runs\commander_bc3c.npz size_mb=7.53
RETROFIT bc3_md5=b4f8e6a31494c67931939811668356bb
CHECK4 other_keys_identical=25 label_target_cell_diff=1886 written=1886
CHECK1 written=1886 (bar >=1880)
CHECK2 distinct_coarse_after_load=58 labelled=2031 (bar distinct>=50)
CHECK3 roundtrip_in_cell=2164/2164 outside_float32_eps=0 budget_fine_diff=6 budget_coarse_diff=1
CHECK6 dataset loaded rows=4090 obs_version=3 labelled=2031 distinct=58 slot_labelled=2164
CHECK6 dataset_scored_in_coarse_mask=2031 of labelled=2031
CHECK6 coherence_labelled_eq_scored=True labelled_not_scored=0
RETROFIT_DONE written=1886 distinct_coarse=58 labelled=2031
```
wall clock 47.8 s (exit 0). Run twice: once before the comment-only 79-column fixes and once
with the shipped file; byte-identical output (`3e245b9e1a6b05eec7f839b2a5f98223`), so the
reported numbers come from the shipped script.

Independent re-check of the produced file (separate one-off invocation, no new file):

```
VERIFY written=1886 diff_subset_of_candidates=True
VERIFY derived_match=1886/1886          # stored value == y*512+x from entities*extent
VERIFY written_block_legal=1886/1886    # via the loader's own coarse_mask()
VERIFY pre_existing_kept=145/145        # 145 SCOUT labels byte-identical
VERIFY labelled=2031 scored=2031 distinct_coarse=58
VERIFY distinct_fine_written=601 x_range=[17,85] y_range=[15,223]
VERIFY top_block_count=203              # busiest single coarse block
VERIFY written_per_kind=[(1, 106), (2, 124), (3, 1463), (4, 193)]
VERIFY kept_block_illegal_rows=278
md5 runs/commander_bc3.npz  b4f8e6a31494c67931939811668356bb
md5 runs/commander_bc3c.npz 3e245b9e1a6b05eec7f839b2a5f98223
```

### 7.4 The six numbers

| # | criterion | measured | verdict | first pass |
|---|-----------|----------|---------|------------|
| 1 | `written`, expect ~1886, bar >=1880 | **1886** of 2164 candidates (0.8715) | **PASS** | 1729 |
| 2 | `distinct(coarse_cell(label_target_cell >= 0)) >= 50` | **58** | PASS | 52 |
| 3 | self-consistency + honest error budget | **2164/2164** candidates satisfy `fx <= entities*map_w < fx+1` (same for y); `outside_float32_eps=0`; `max_resid_beyond_half_cell=0.000e+00`; floor-vs-round moves the **fine** cell on **6** rows (all in y) and the **coarse block** on **1**; `written_of_fine_diff=6`, `written_of_coarse_diff=1`; 11 rows within 1e-3 lepton of a cell edge, 13 within the float32 tolerance | PASS (budget reported, not resolved) | 6 / 1 (identical) |
| 4 | coverage by kind, both guard levels side by side | BUILDING n=189 **fine 0.159 / block 0.561**; VEHICLE n=1651 **0.848 / 0.886**; INFANTRY n=130 **0.854 / 0.954**; AIRCRAFT n=194 **0.969 / 0.995**; overall 0.7990 (1729) vs 0.8715 (1886). Actual writes per kind: BUILDING **106** (was 30), VEHICLE **1463** (1400), INFANTRY **124** (111), AIRCRAFT **193** (188) | PASS | only fine written, coarse as reference |
| 5 | nothing else changes | 25 other keys shape+dtype+values identical (floats with equal NaN counts); `label_target_cell` differing elements = **1886 = written**; diff rows are a subset of the 2164 candidates; 145 pre-existing cells untouched; key set identical | PASS | 1729 |
| 6 | `CommanderBCDatasetV2(runs/commander_bc3c.npz)` loads with `allow_pickle=False`, `obs_version` stays `[3]` | loads, rows=4090, `obs_version=3` (the `<3` recompute branch not tripped); loader's own post-coarse view: `labelled=2031`, `distinct=58`, `slot_labelled=2164`, `scored_in_coarse_mask=2031/2031` | **PASS** | 1874/1874 |

`bc3.npz` after the run: md5 **`b4f8e6a31494c67931939811668356bb`** — byte-identical to the
input, as required (re-checked with `certutil` after both runs).

### 7.5 Criterion 6 coherence: does it now hold?

**Yes — and now at the level that actually matters.** `labelled = 2031` (1886 written + 145
pre-existing SCOUT) and the loader's own `scored_in_coarse_mask = 2031`, i.e.
`labelled_not_scored = 0`. This is structural rather than lucky: the guard is the loader's
`coarse_mask` reduction applied to the same rows, so every label that is counted is a label
`masked_ce` will gather as valid. The script now aborts if the two ever disagree
(`CHECK6 coherence_labelled_eq_scored` + `blocked()`). Note the coherence under the first
pass was stronger in one respect and weaker in another: the old fine guard also gave
labelled == scored (1874/1874) but only by *excluding* 157 rows that training would
willingly have scored.

### 7.6 Concerns / follow-ups (not acted on)

* **Recorder-vs-retrofit guard divergence.** The Task 2 brief
  (`runs/_sdd/.../task-2-brief.md:118-122`, and the same text in the plan doc) has the
  recorder's `label_with_target_cell` check the **fine** bit (`flat[cell]`), i.e. the level
  this rerun just abandoned for bc3c. `env/commander_contract_v2.py` does not contain that
  function yet (another agent is editing it), so this retrofit could not and did not touch
  it. If the recorder keeps the fine check, live-collected corpora will carry ATTACK cell
  coverage ~0.80 while bc3c carries 0.8715 — and the BUILDING line will differ most
  (0.159 vs 0.561). The ablation will then be comparing corpora labelled at two different
  grid levels. Ruling needed: move the recorder guard to the block level too, or accept the
  mismatch. (Nothing in the currently-shipping `dagger_commander.teacher_to_v2:57-62`
  guards at all, so that path is *laxer* than both.)
* **The 1 coarse-diff boundary row is real, not resolved.** Row 1267 (`fine=40492`,
  rounding-instead-of-truncating would give `41004`) sits within float32 reconstruction
  error of a coarse block edge, so the block it is supervised into could in principle be the
  neighbour. It is written (block-legal either way, `coarse_diff=True` row verified
  fine-legal and block-legal). Exposure is unchanged by this fix: all 6 boundary rows are
  fine-legal too, so the first pass wrote the same 6/1.
* **83 rows remain unwritten by both guards' difference**: 278 candidates have no legal cell
  anywhere in their block (targets outside the known/passable region). BUILDING still keeps
  83 of 189 unwritten (0.561) — if the controller wants full building coverage, that needs
  the out-of-scope `_passable_near`/nearest-legal-inside-block semantic, i.e. labelling a
  cell that is *not* the target object's own cell. Named here, not done.
* Still not done, by instruction: no training, no engine batch, no `_abl_eval.py` change, no
  `env/*.py` change, no git, no labelling of non-ATTACK rows. `runs/_retrofit_probe.py`
  untouched.

