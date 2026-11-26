# Task 1 review — `grid[1]` 块内取最大 + `entity_flags` 精确入库

Reviewer: task-reviewer agent, 2026-10-23. Read-only review; no files edited except this report.
Inputs: plan Task 1 + Global Constraints, `task-1-report.md`, and the actual code. Every report
claim re-checked against source; every test re-run on the mandated interpreter
`C:\Users\Alpha\.conda\envs\ra2ai\python.exe` (numpy 1.26.4).

## Verdicts

- **Spec compliance: PASS**
- **Code quality: APPROVE** (3 Important follow-ups, none blocking within Task 1's authorized scope)

---

## 1. Spec compliance — step by step

| Step | Status | Evidence |
|---|---|---|
| Step 1 — failing test written | ✅ | `env/test_obs_fairness.py:41-46` (4 numeric checks incl. `no-spread==2.0`), `:60-71` (flags dtype/shape/bit-exact words, encode wiring via `grid[1]`), `:73-77` (`map_grid is None` path). Real asserts + explicit `return 1`; `raise SystemExit(main())` at `:85`. |
| Step 2 — ImportError first | ✅ (as declared) | Report §2 shows `ImportError: cannot import name '_resize_map_max'`, matching the plan's Expected. Order is not independently reproducible; nothing in the final state contradicts it. |
| Step 3 — `_resize_map_max` + `grid[1]` + flags | ✅ | `_resize_map_max` at `env/commander_observation.py:35-49` — character-level match with the plan snippet. `grid[1] = _resize_map_max(known, cfg.grid_size)` at `:125`; `entity_flags` allocation `:70`, `entity_flags[i] = int(row[6])` after `entity_mask[i] = True` at `:88-89`; key returned at `:162`. |
| Step 4 — green + regressions | ✅ | I ran: `TEST_FAIRNESS_OK n=4` (exit 0); `env/_commander_policy_v2_test.py` → `COMMANDER_POLICY_V2_OK 8 cell_logits 4096`; `env/_commander_policy_test.py` → `COMMANDER_POLICY_OK`; `env/test_dagger_labels.py` → `TEST_DAGGER_LABEL_OK n=8`; all 5 changed files `py_compile` clean. |
| Step 5 — dagger + merge wiring | ✅ | `env/dagger_commander.py:56` `OBS_VERSION = 4`, consumed at `:308` inside `_dump()`; flags stacked at `:324-332` with `DAGGER_FLAGS_MISSING <count>` at `:334` (no exception raised). `env/merge_commander.py:182-187` zero-fill missing shards (`np.zeros((kept_rows, width), np.int32)`), `MERGE_FLAGS missing=N` printed at `:196`, width via `_flags_width` `:73-78`. |
| Step 6 — offline re-check | ✅ | `runs/_fair_check_corpus.py:44-45` prints the plan's exact line format; `leaked = rows_enemy - discovered_set` with `enemy = alive & entities[...,1]==0` (`:39-43`); bc3 (no flags) → `FAIR_CHECK_UNAVAILABLE` + exit 0 — **verified live, exit 0**. |
| Step 7 — ledger | ✅ | `runs/_sdd/plan-2026-10-23-observation-rules-card/progress.md:18-44` has `Task 1: complete`, all five md5s (each verified identical to the files on disk this run) and test output lines. Ledger-path switch from the old plan (report deviation 6) accepted: the current plan's own ledger is the natural home and the deviation is documented. |

### Interfaces

- `OBJECT_FLAGS_DISCOVERED = 1 << 8` "reused from `native_commander_adapter`, no re-hardcoding": the repo has **no** `OBJECT_FLAGS_DISCOVERED`; the single source is `OBJECT_DISCOVERED = 1 << 8` at `env/native_commander_adapter.py:80`. Importers use it: `runs/_fair_check_corpus.py:19`, `env/test_obs_fairness.py:15`. No literal `256`/`1<<8` reintroduced anywhere. Accept — renaming a nonexistent symbol is impossible; the spirit (single source) is satisfied.
- `entity_flags` = `np.zeros((cfg.max_entities,), dtype=np.int32)`, raw `row[6]` word per alive row: exact (`commander_observation.py:70,89`). Kept as a separate array, not an 11th entity column — matches the plan's Interfaces (the #98 wording loses to the plan text); `ENTITY_DIM` stays 10 (`:21`).

### Global constraints

- **Interpreter**: every command in this review ran under `ra2ai` python. ✅
- **bc3 read-only**: md5 `b4f8e6a31494c67931939811668356bb` before AND after running the full test set — unchanged. ✅
- **No `allow_pickle=True`**: `merge_commander.py:128`, `train_commander_bc_v2.py:84`, `runs/_fair_check_corpus.py:26` all `allow_pickle=False`; grep finds no `allow_pickle=True` in the touched paths. ✅
- **OBS_VERSION bump + old branches alive**: bump 3→4 (`dagger_commander.py:56`). `env/train_commander_bc_v2.py` is untouched this task; the `obs_version < 3` recompute branch (`:91-100`) is byte-intact and only fires below 3. The dataset reads keys explicitly (`entities`/`entity_mask`/`grid`/`global_`/labels), so the extra `entity_flags` key is inert — v4 loads on the same "no recompute" path as v3. Old checkpoints unaffected: grid channel count 4 (`commander_observation.py:22`) and ENTITY_DIM 10 unchanged; `test_dagger_labels.py` green proves Task 0's `is_dead_label` (`dagger_commander.py:79-87`, call site `:465`) survived. ✅
- **Fairness red line**: grep over the repo for `entity_flags` — consumers are only the encoder (emit), `_dump` (persist), merge (persist), `_fair_check_corpus` (offline re-check), the test. No policy/eval/trainer code reads it as a feature. ✅ (see Quality note on PPO's anonymous all-key copy below)
- **Scope: only `grid[1]`**: `grid[0] = _resize_map(passable, ...)` at `:124`, `grid[2] = _resize_map(ore_norm, ...)` at `:127` — centre sampling intact for MOVE legality and ore amount. No violation. ✅
- **Tests assert + preflightable**: explicit `return 1` path + real `assert`s + `raise SystemExit(main())`; non-zero exit blocks a batch. ✅

---

## 2. Declared deviations — adjudication

**(a) `block[7,5]` → `block[5,7]`: ACCEPT.**
Fixture `known[8*5+5, 8*7+4]` = pixel (row 45, col 60). Coarse scale is 512/64 = 8, so the owning block is row 45//8 = **5**, col 60//8 = **7** (numpy row-major). The plan's assertion `block[7,5]` reads rows 56-63 × cols 40-47 — a region the fixture never sets — so the plan test could never pass as written. The implementer's corrected `block[5,7]` at `env/test_obs_fairness.py:44` is verified by execution: `block-max-offset got=1.0 ok`.
Does the test still catch the nearest-neighbour bug? Yes: `centre-sample-misses` (`centre[0,0]==0.0`, `:42`) demonstrates the bug's signature, `block-max-finds-it` (`block[0,0]==1.0`, `:43`) demonstrates the fix, and `no-spread==2.0` (`:45`) rules out a degenerate all-ones implementation. I additionally confirmed with a random 512×512 mask that `_resize_map_max` equals per-8×8-block `any` exactly (`np.array_equal` true).

**(b) `global[5]` (`known_frac`) discontinuity across v3/v4 corpora: ACCEPTABLE, with a documentation finding.**
`known_frac = float(grid[1].mean())` (`commander_observation.py:142`) now averages block-max cells, so v4 values are systematically ≥ v3 values — not comparable. This is the intended R27 semantic change, it is behind the mandated `OBS_VERSION=4` bump, and the npz embeds `obs_version`, so a version-aware reader can distinguish corpora. The report documents it (§6 first bullet). No existing code was found that compares `global[5]` across corpora (only `_retrofit_apply.py` checks `obs_version` stability, not globals semantics). The weakness is discoverability in the code itself — see Important finding I3.

---

## 3. Failure-mode hunt (reviewer's own probes)

- **`np.maximum.reduceat` edge cases** — all branches return `(size, size)` float32:
  - h < size (e.g. 32×32 → 64): `yi` has duplicates → empty slices → numpy yields `array[yi[i]]` per duplicate (block of one fine row); no crash, correct semantics, verified (`sum=4` for a single pixel at 32→64, each fine row mirrored into 2 coarse rows).
  - Non-square 238×122 → 64: no crash; corner pixels preserved; last index (234/120) covers the remainder correctly — no `reduceat` tail bug because `yi[-1] = floor(63*h/size) ≤ h-1` always.
  - Empty map (h==0 or w==0): early return `zeros((size,size), float32)` (`:43-44`). 1×1 map: all ones (4096). Float input (non-bool): fine.
  - `env/_commander_policy_test.py` (32×32 map) passing confirms the duplicate-index branch under real config.
- **`entity_flags[i] = int(row[6])` with uint32 words ≥ 2^31** — numpy 1.26.4 scalar assignment **raises `OverflowError`** (verified both with a raw array and through `encode` on a synthetic `0x80000101` word): loud failure, never silent mangling or wrap. For the goal (exact bit re-check of `1<<8`), int32 is defensible: observed flag bits max out at `1<<9` (`faststate.py:84-95`, `native_commander_adapter.py:77-81`), and bit 31 would fail loudly rather than corrupt. But it would crash the collection loop mid-episode if the engine ever sets bit 31 — see Minor M2.
- **`map_grid is None`** — `encode` returns `entity_flags` unconditionally (`:159-165`); test asserts key presence, int32 dtype, zeros on dead rows, exact words on alive rows for the None path (`test_obs_fairness.py:73-77`). ✅
- **`_dump()` fallback shape** — `np.zeros(len(s["entities"]))` is `len == max_entities` (entities is `(512, 10)`), so the stacked payload is `(n, 512)` int32: **right shape, not a wrong shape**. The weakness is downstream distinguishability, not shape — see Important I1.
- **`runs/_fair_check_corpus.py` false alarm** — a merged corpus containing zero-filled old-shard rows reports `leaked>0` and exits **1**, and nothing in the npz marks which rows had no flags column (only a scalar `obs_version` survives). The report (deviation 3, §6) states the operational rule "see `MERGE_FLAGS missing>0` → don't trust `leaked`", but the code has no guard. bc3-without-flags is handled correctly (`UNAVAILABLE`, exit 0). See I1. Exit codes otherwise right: 0 = clean/old-corpus-absent, 1 = leak, 2 = shape corruption (`_fair_check_corpus.py:28-38,46`).

---

## 4. Code quality findings

### Important

- **I1 — Zero-filled `entity_flags` is not machine-distinguishable from a genuine leak.** `merge_commander.py:182-187` + `dagger_commander.py:324-330` follow the plan exactly, but a v4+v3 merge yields `obs_version=4` with old rows' flags all-zero; `_fair_check_corpus.py:43-46` then exits 1 on `leaked>0`, blocking a batch on a false alarm. Acceptable today only because the #66 path (`_collect_bc3.sh:80,89` → `dagger_commander.py`) produces uniform v4 shards. Fix cheaply when convenient: persist a merge marker (e.g. `entity_flags_missing_rows` count, or per-shard obs_version ranges) in the npz/audit and have FAIR_CHECK print `leaked=N (unflagged_rows=M)` so a human/CI can subtract M. File: `runs/_fair_check_corpus.py:39-46`, `env/merge_commander.py:177-196`.
- **I2 — `record_commander_harness.py:211` still stamps `obs_version=3` while its grid comes from the changed encoder** — any corpus recorded via that harness would carry v4 block-max `grid[1]`/`global[5]` semantics labelled as v3, with no flags column. This is outside Task 1's file list (implementer documented it, report §6), so it is not a spec violation, but it is a live mislabel hazard introduced by this change; must be version-stamped before any batch uses that recorder.
- **I3 — The `global[5]` semantic break is invisible in the code.** `commander_observation.py:142` (`known_frac = grid[1].mean()`) has no comment tying the discontinuity to `OBS_VERSION=4`; only the report §6 and the version number carry it. A one-line comment at the `values` list (or in `_resize_map_max`'s docstring) is the cheapest fix; recommend folding into the next edit of this file (Task 2 won't touch it, so make it a follow-up).

### Minor

- **M1 — `python -O` neuters half the test.** The flags assertions in `test_obs_fairness.py:60-77` are bare `assert`s, stripped under `-O`; only the numeric `checks` list guarantees non-zero exit. Preflight should never use `-O`, but using the same explicit-comparison style as `checks` would make the file interpreter-flag-proof.
- **M2 — bit-31 `OverflowError` kills a collection episode.** `commander_observation.py:89` will raise (verified) if the engine ever reports a word ≥ 2^31. Loud > silent, but a per-episode crash of a multi-hour batch is expensive; wrapping the assignment with a clamp-to-int32 via `np.int32(np.uint32(row[6]))` (bit-preserving) would keep the exact-word property and remove the crash. Plan mandated int32, so leaving as-is is spec-correct.
- **M3 — PPO transitions now carry `entity_flags` cast to float32** (`train_commander_ppo_v2.py:436-438` copies every obs key; all readers use explicit keys, so behavior is unchanged — verified by grep). ~2 KB/transition cost, already recorded in report §6. Exact for current words (float32 integers < 2^24); do not let this cast creep into any re-check path.
- **M4 — `_flags_width` (`merge_commander.py:73-78`) accepts `ndim in (2, 3)` loosely** and reads `shape[1]`; fine for the actual `entity_flags [N,512]` / `entities [N,512,10]` layouts, but it would silently give the wrong width if someone ever passed a flat `[N]` flags array. Not reachable today.
- **M5 — Report §7.1 is right that `_dump` has no direct offline test.** The existing `ast`-wiring-test convention (`env/_recorder_payload_test.py`) should gain the "`entity_flags` before `np.savez_compressed`" check the report suggests; deferred is acceptable, but it belongs on the ledger so it isn't lost.

### Not findings (verified correct)

- Merge `out_obs = max(out_obs, obs_version)` (`merge_commander.py:139`) is a necessary, backward-safe correction of the plan (deviation 4): bc3 (obs 3, contract 2) still merges as 3; without it a v4 merge would be mislabelled 3 and FAIR_CHECK's whole version premise dies.
- The `no-spread` check plus the exact `array_equal` vs. reshape-`any` probe confirm block-max neither loses nor smears pixels.
- All five file md5s in the report and ledger match the files on disk; all quoted test outputs reproduce verbatim on this machine.

---

## 5. Bottom line

Task 1 is implemented to spec, the scope fence around `grid[0]`/`grid[2]` held, bc3 stayed byte-identical under the full test suite, Task 0 is intact, and both declared deviations are adjudicated **accepted** (with (b) requiring the I3 comment follow-up). APPROVE/PASS; the three Important items are follow-ups that must not be silently dropped, and I1/I2 should land before anything other than the uniform-v4 #66 pipeline touches FAIR_CHECK.
