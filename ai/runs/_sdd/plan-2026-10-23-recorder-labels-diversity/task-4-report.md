# Task 4 report — can bc3's ATTACK labels be given a cell offline?

Status: **DONE** (probe ran, verdict reached). Budget respected (~20 min, one probe, no engine).
Verdict: **`RETROFIT-ABORT`** — bc3 must not be treated as a source of targeting data.

## 0. Files

- Created: `C:\Projects\hsjj\ai\runs\_retrofit_probe.py` (only file written by this task).
- Read-only: `C:\Projects\hsjj\ai\runs\commander_bc3.npz` — byte-identical before/after
  (`md5 b4f8e6a31494c67931939811668356bb`, 7 896 934 bytes, both times).
- Not created: `runs/_retrofit_apply.py` (Step 3's RETROFIT-OK branch — out of scope, and the
  verdict does not call for it). No git command run.

## 1. Keys / shapes verified before running

`np.load(..., allow_pickle=False).files` → 26 keys. The ones the probe addresses:

| key | dtype | shape | note |
|---|---|---|---|
| `entities` | float32 | (4090, 512, 10) | col 2/3 = x/y normalised by map extent |
| `entity_mask` | bool | (4090, 512) | |
| `label_target_slot` | int64 | (4090,) | -1 or 0..218; **2164 rows** have >= 0 |
| `label_target_cell` | int64 | (4090,) | only **145** rows >= 0, all the single value **7231** (y=14, x=63); **0** of the 2164 ATTACK rows carry a cell — the gap the plan describes, confirmed |
| `mask_target_cell` | int8 | (4090, 262144) | = 512×512 **fine** grid, so the reshape chain is valid |
| `global_` | float32 | (4090, 16) | cols 6/7 = `map_w/512`, `map_h/512` — see §5 |

Grid semantics confirmed in code, not assumed: `env/native_commander_adapter.py:365-376` builds
`mask["target_cell"]` as a (512,512) array with `cells[:h,:w] = passable ∧ known` at **natural map
cell resolution** (h/w = map height/width clipped to 512, zero padding outside), and
`env/commander_contract_v2.py:17` sets `MAP_CELLS = 512*512`. Normalisation is
`entities[i][2] = row[3]/(map_w*256)`, `[3] = row[4]/(map_h*256)` (`env/commander_observation.py:71-83`),
so `nx * map_w` is exactly the target object's fine cell column — the probe's scale hypothesis is sound.

`contract_version = [2]`, `obs_version = [3]`.

## 2. What I changed relative to the brief's code (one token)

The brief's Step-1 code **crashed as written**:

```
ValueError: cannot reshape array of size 138496 into shape (2164,4096)
```

Cause: in `...reshape(rows.size, 64, 8, 64, 8).any(axis=(1, 3))` the five axes are
(rows, coarse_y, fine_y, coarse_x, fine_x); `axis=(1, 3)` reduces the **coarse** axes and leaves
(rows, 8, 8) = 138 496 elements. The coarse view needs the **fine** axes reduced.

Fix applied: `any(axis=(1, 3))` → `any(axis=(2, 4))`. Verified on a synthetic grid before touching
the corpus: one legal fine cell at (y=9, x=17) → coarse view True at [1, 2] → flat index 66 =
`1*64+2`, which matches the sweep's `idx = cy*64+cx` convention. Everything else in the file is
verbatim, including `allow_pickle=False`, the `del d, ent` line, the 64..512 sweep and the gates.

## 3. Command and real output

```
C:\Users\Alpha\.conda\envs\ra2ai\python.exe runs/_retrofit_probe.py     (cwd C:\Projects\hsjj\ai)
```

```
RETROFIT rows=2164 visible=1.000 nx=[0.069,0.543] ny=[0.126,0.938]
RETROFIT w=64 legality=0.028 distinct=1
RETROFIT w=128 legality=0.465 distinct=28
RETROFIT w=192 legality=0.161 distinct=15
RETROFIT w=256 legality=0.379 distinct=26
RETROFIT w=320 legality=0.107 distinct=11
RETROFIT w=384 legality=0.017 distinct=3
RETROFIT w=448 legality=0.000 distinct=0
RETROFIT w=512 legality=0.000 distinct=0
RETROFIT_BEST width=125 legality=0.466 distinct_coarse=31
RETROFIT-ABORT
```

(The brief's "Expected: 6 行 `RETROFIT w=…`" under-counts; 64..512 step 64 is 8 lines. Harmless.)

## 4. Verdict sanity-check (job item 4)

- **Interior optimum, not a boundary.** Best is width=125, inside (64, 512); the two boundary
  samples w=64 (0.028) and w=512 (0.000) are far worse, so the true extent(s) are **inside** the
  searched range and the sweep was not truncated. No need to widen it.
- **The two numbers are mutually consistent, no degenerate trap.** Degeneracy would look like *high*
  legality on a *handful* of cells; the sweep's low end does the opposite (w=64: legality 0.028,
  distinct 1), so small widths are not rewarded. The winner 125 pairs legality 0.466 with
  distinct 31 — a moderate spread, and both gates fail independently
  (0.466 < 0.90 **and** 31 < 50). The abort does not hinge on one borderline reading.
- **Two local maxima, and that is the diagnostic.** w≈125 (0.466) and w≈256 (0.379) — the sweep is
  being pulled by **two different map extents**, and one global width can only fit one of them.
  §5 confirms this and shows it does not change the verdict.

## 5. Finding: the brief's premise "map_w/map_h were never persisted" is wrong — and it still aborts

`global_` carries the extent: `env/commander_observation.py:132-133` writes
`map_w/512.0` at index 6 and `map_h/512.0` at index 7. Reading the corpus (`round(g[:,6]*512)`):

- the 2164 ATTACK rows come from exactly **two square maps**: extent **122** (1089 rows) and
  **238** (1075 rows) — a near 50/50 split, which explains the two maxima;
- `map_w == map_h` for every row, so the square-map assumption itself is fine.

I then checked the *upper bound* of what the retrofit could ever reach — per-row exact extent
instead of the swept global width (read-only diagnostic, not folded into the probe):

| scale used | legality | distinct_coarse |
|---|---|---|
| swept single width (best = 125) | 0.466 | 31 |
| per-row true extent (122 / 238) | **0.872** | **57** |
| extent 122 rows alone | 0.923 | 32 |
| extent 238 rows alone | 0.820 | 25 |

So the probe's ABORT is **root-caused, not mysterious**: the single-width design (plus the missing
`axis` fix) was costing ~0.41 legality. Even with the exact per-row extent the corpus does **not**
clear the plan's 0.90 gate (0.872), and per-extent distinct stays 25–32 (< 50). Correcting the
probe's known weakness does **not** flip the verdict — it only tells us the failure is about label
*coverage* and mask agreement, not about the scale being unknowable. Reporting this rather than
silently exploiting it: the fix would mean rewriting the probe into a per-row, per-axis estimator,
which is the scope creep this task was fenced against.

Two honest caveats about what any retrofit could have claimed:

- Legality here is measured on a **coarse-ANY** view (a 64×64 block counts as legal if any of its
  64 fine cells is legal). That is the right notion for the 64×64 location head
  (`train_commander_ppo_v2.py:232`), but it inflates legality relative to a fine-cell test.
- There is **no ground truth to validate against** — the 145 existing cell labels are one constant
  (7231) and the 2164 ATTACK rows have none. A passing probe could only ever demonstrate
  mask-agreement (self-consistency), never that the estimated cell is where the teacher aimed.

## 6. What the verdict implies (brief's Step 3, branch named but not executed)

`RETROFIT-ABORT` → **do not touch bc3 for targeting.** Take the second branch:

1. Targeting supervision comes only from **Task 5's new corpus** (with Task 2's recorder fix,
   i.e. the future corpora that actually store `target_cell`).
2. Tasks 6/95 should train the location head on the new data only; bc3 stays useful for
   mode/group/unit-slot/target-slot supervision, and its rows without a cell must keep masking the
   location head out of the loss rather than being fed the constant 7231.
3. If the new corpus still misses plan item #218, the backup is the teacher-side
   `_passable_near(adapter, adapter._object_cell(slot))` — a separate task, not in this plan.
4. Do not let "bc3 is 0.872 away from being retrofit-able" become a hidden reason to re-run the
   probe later; the gate was chosen because 13 % silent label corruption on a location head is not
   acceptable supervision, and that judgement is unchanged by §5.

Actionable side note for whoever owns the recorder (Task 2 / #91): persisting `map_w/map_h` as
explicit columns would be nice-to-have, but they are **already** recoverable from `global_[:, 6:8]`,
so nothing is actually missing there.
