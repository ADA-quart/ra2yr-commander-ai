# Task 4b — review-findings closure report (2026-10-23)

Scope: two process-hygiene findings in offline tooling. No data defect; the
accepted artifact `runs/commander_bc3c.npz` was verified correct by the reviewer
and was **not** touched by this work.

Files written: `runs/_retrofit_apply.py`,
`runs/_sdd/plan-2026-10-23-recorder-labels-diversity/_diff.sh`, this report.
Scratch output went to `C:\Users\Alpha\AppData\Local\Temp\retrofit4b\` (outside
the repo). No `env/*.py`, no new dependency, no engine/batch/training launched.

## Finding 1 — `runs/_retrofit_apply.py`

Final ordering (all gates before any byte is written):

1. load `commander_bc3.npz` read-only + structural/shape/dtype validation;
2. derive map extents, candidates, fine cells, block legality (R16), error
   budget, round-trip — all prints unchanged;
3. build `new_cell` **in memory**, count `written`;
4. in-memory verification block:
   `nothing to write` → `obs_version != 3` → loader-view coherence
   (recomputed with the loader's own `coarse_cell`/`coarse_mask`,
   `train_commander_bc_v2.py:66-79`/`:109-116`, so CHECK6 needs no file) →
   **BAR1-COVERAGE** `written >= 1880` → **BAR2-DIVERSITY**
   `distinct_coarse >= 50`. The two bars now abort (they used to be print-only,
   which is how 1729 shipped with exit 0); each has its own message so a log
   reader can tell which bar fired. CHECK1..CHECK6 print lines are kept.
5. write to `out.parent/<stem>.<pid>.tmp.npz` (temp lives next to the
   destination because Windows `os.replace` only works within one volume; the
   `.npz` suffix stops `savez` appending a second one);
6. read-back of the temp file vs a fresh source load, key by key
   (key set, shape/dtype, float `equal_nan`, CHECK4 diff count == `written`);
   `NpzFile.close()` before replacing, otherwise an open handle makes
   `os.replace` fail on Windows;
7. `os.replace(tmp, out)` — the only moment the destination changes;
8. `finally: unlink(tmp)` — a gate anywhere in 5-6 leaves the destination
   untouched and removes the temp.
9. `RETROFIT_DONE` print.

`--out PATH` / `--out=PATH` added; **default is the old path**
(`runs/commander_bc3c.npz`), so existing behaviour is unchanged. Extra guards:
refuses `--out` == the read-only source corpus, a non-`.npz` suffix, a missing
parent directory, and unknown argv. Argument validation runs before
`np.load(SRC)`.

### py_compile + default path

```
PY_COMPILE_OK
default_out = C:\Projects\hsjj\ai\runs\commander_bc3c.npz | DEFAULT_DST = C:\Projects\hsjj\ai\runs\commander_bc3c.npz
out_is_real_artifact = True
```

### Refactored run (temp out, repo artifact not used)

```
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
RETROFIT bc3_md5=b4f8e6a31494c67931939811668356bb
CHECK1 written=1886 (bar >=1880)
CHECK2 distinct_coarse_after_load=58 labelled=2031 (bar distinct>=50)
CHECK3 roundtrip_in_cell=2164/2164 outside_float32_eps=0 budget_fine_diff=6 budget_coarse_diff=1
CHECK6 dataset loaded rows=4090 obs_version=3 labelled=2031 distinct=58 slot_labelled=2164
CHECK6 dataset_scored_in_coarse_mask=2031 of labelled=2031
CHECK6 coherence_labelled_eq_scored=True labelled_not_scored=0
CHECK4 other_keys_identical=25 label_target_cell_diff=1886 written=1886
RETROFIT wrote=C:\Users\Alpha\AppData\Local\Temp\retrofit4b\bc3c_refactor_check.npz size_mb=7.53
RETROFIT_DONE written=1886 distinct_coarse=58 labelled=2031
EXIT=0
```

### Key-by-key vs the real `commander_bc3c.npz` (read-only numpy, `allow_pickle=False`)

```
key count real=26 mine=26 | keyset_equal=True
action                 shape=(4090, 8)         dtype=int64   identical=True
contract_version       shape=(1,)              dtype=int64   identical=True
entities               shape=(4090, 512, 10)   dtype=float32 identical=True
entity_mask            shape=(4090, 512)       dtype=bool    identical=True
frame                  shape=(4090,)           dtype=int64   identical=True
global_                shape=(4090, 16)        dtype=float32 identical=True
grid                   shape=(4090, 4, 64, 64) dtype=float32 identical=True
label_group            shape=(4090,)           dtype=int64   identical=True
label_item_id          shape=(4090,)           dtype=int64   identical=True
label_mode             shape=(4090,)           dtype=int64   identical=True
label_queue            shape=(4090,)           dtype=int64   identical=True
label_repeat           shape=(4090,)           dtype=int64   identical=True
label_target_cell      shape=(4090,)           dtype=int64   identical=True
label_target_slot      shape=(4090,)           dtype=int64   identical=True
label_unit_slot        shape=(4090,)           dtype=int64   identical=True
mask_group             shape=(4090, 4)         dtype=int8    identical=True
mask_item_id           shape=(4090, 1024)      dtype=int8    identical=True
mask_mode              shape=(4090, 11)        dtype=int8    identical=True
mask_queue             shape=(4090, 5)         dtype=int8    identical=True
mask_repeat            shape=(4090, 4)         dtype=int8    identical=True
mask_target_cell       shape=(4090, 262144)    dtype=int8    identical=True
mask_target_slot       shape=(4090, 4096)      dtype=int8    identical=True
mask_unit_slot         shape=(4090, 4096)      dtype=int8    identical=True
obs_version            shape=(1,)              dtype=int64   identical=True
reason                 shape=(4090,)           dtype=<U54    identical=True
scenario               shape=(4090,)           dtype=int64   identical=True
keys_compared=26 mismatches=NONE
real_bc3c written_vs_bc3=1886 distinct_coarse=58 labelled=2031 overwritten_existing=0
mine_bc3c written_vs_bc3=1886 distinct_coarse=58 labelled=2031 overwritten_existing=0
```

All 26 keys value-identical (float keys with `equal_nan=True` plus NaN-count
equality); written count 1886 of 2164 candidates and 58 distinct coarse blocks
reproduce; `overwritten_existing=0` proves the 145 SCOUT cell labels are never
touched. **Do not compare md5 of the two `.npz` files**: `np.savez_compressed`
stores zip member timestamps, so byte-identical content is not required for
identical data (here the sizes do happen to match, 7900551 B, but that is not
the evidence).

### Bar aborts actually abort, and leave nothing behind

Both tests ran an in-memory patched copy of the script (bar raised by 1) — no
file was written for either test:

```
[BAR1] exit=1  -> ['CHECK1 written=1886 (bar >=1887)', 'CHECK2 distinct_coarse_after_load=58 labelled=2031 (bar distinct>=50)', 'RETROFIT-BLOCKED: BAR1-COVERAGE: written=1886 is below the accepted bar (>=1887); no file was written']
[BAR1] artifact created? False
[BAR2] exit=1  -> ['CHECK1 written=1886 (bar >=1880)', 'CHECK2 distinct_coarse_after_load=58 labelled=2031 (bar distinct>=59)', 'RETROFIT-BLOCKED: BAR2-DIVERSITY: distinct coarse blocks=58 is below the accepted bar (>=59); written=1886; no file was written']
[BAR2] artifact created? False
temp dir new files during bar tests: NONE
```

### `--out` guards (instant: they run before the corpus is loaded)

```
--- --out C:/Users/Alpha/AppData/Local/Temp/retrofit4b/nope/dir.npz
RETROFIT-BLOCKED: --out directory C:\Users\Alpha\AppData\Local\Temp\retrofit4b\nope does not exist
exit=1
--- --out runs/commander_bc3.npz
RETROFIT-BLOCKED: refusing to write the read-only source corpus
exit=1
--- --out C:/Users/Alpha/AppData/Local/Temp/retrofit4b/x.txt
RETROFIT-BLOCKED: --out must end in .npz (got C:\Users\Alpha\AppData\Local\Temp\retrofit4b\x.txt)
exit=1
--- --bogus 1
RETROFIT-BLOCKED: unknown argument '--bogus' (only --out is accepted)
exit=1
```

### Real artifact and source corpus untouched

```
before: -rw- 7900551 2026-10-23 01:13:18.799225900 +0800 runs/commander_bc3c.npz   md5 3e245b9e1a6b05eec7f839b2a5f98223
after : -rw- 7900551 2026-10-23 01:13:18.799225900 +0800 runs/commander_bc3c.npz   md5 3e245b9e1a6b05eec7f839b2a5f98223
bc3 read-only corpus: b4f8e6a31494c67931939811668356bb  (matches the expected md5)
```

## Finding 2 — `_diff.sh snap` silently overwriting the base image

`snap` now scans every target snapshot path first; if any already exists it
prints `SNAP-REFUSED task=N snapshot already exists for: <paths> (nothing
copied)` to stderr and exits 1 **before copying anything** — all-or-nothing, so
a mixed fresh+existing invocation cannot half-update a slot. `pkg` is unchanged
(only a header comment line documents the new refusal).

```
=== bash -n === SYNTAX_OK
=== A. snap zz on two existing repo paths ===
SNAP task=zz files=2
exit=0
c3bf456b4ac562a20f4624f38827dba1 *snap/tzz/runs#_retrofit_probe.py
c299f4bc22156b842e79d085810d5445 *snap/tzz/runs#_sdd#plan-2026-10-23-recorder-labels-diversity#_diff.sh
=== B. re-snap the same slot+paths (the exact mistake from Task 5b) ===
SNAP-REFUSED task=zz snapshot already exists for: runs/_sdd/plan-2026-10-23-recorder-labels-diversity/_diff.sh runs/_retrofit_probe.py (nothing copied)
exit=1
=== C. mixed: one already-snapshotted + one fresh -> must refuse and copy NOTHING ===
SNAP-REFUSED task=zz snapshot already exists for: runs/_sdd/plan-2026-10-23-recorder-labels-diversity/_diff.sh (nothing copied)
exit=1
=== D. base images unchanged + no partial copy of runs#_ablation.sh ===
runs#_retrofit_probe.py
runs#_sdd#plan-2026-10-23-recorder-labels-diversity#_diff.sh
no partial copy: OK
=== pkg still works on the zz slot ===
.../task-zz-package.md  exit=0   (10 lines, empty diff body -> files unchanged since snap)
```

Cleanup and non-collateral check: `snap/tzz` and `task-zz-package.md` were
removed and only those; `snap/` again holds exactly the 8 real slots
(`t1 t1f t2 t3 t3f t4 t4b t5b`) and every snapshot file's md5 equals the
baseline taken before any of this work — notably `t4b/runs#_retrofit_apply.py`
is still `66b9cf7e2f79c54edbbe6c898a2c0545`, so the Task 4b base image this
report's own edits sit on top of is intact.

```
=== snap/ tree after cleanup === t1 t1f t2 t3 t3f t4 t4b t5b
e6f8fa7662a4bfe5b9e63c793e32717b *t1/env#dagger_commander.py
faaf749e6342e00edd87e4b482679536 *t1f/env#_recorder_payload_test.py
e01350c25e7e0a206d6d7e32fe274fa1 *t2/env#_recorder_payload_test.py
4436b305f07f64c0820f2e023af6b8b5 *t2/env#commander_contract_v2.py
5e39d5d234f2b4db717c7dbae09c1533 *t2/env#dagger_commander.py
6059286c884a0b672558f88e93a89f7c *t3/runs#_abl_eval.py
a6ef856170bb082fc30cb5ad68e9a4a5 *t3f/runs#_abl_eval.py
66b9cf7e2f79c54edbbe6c898a2c0545 *t4b/runs#_retrofit_apply.py
30890613644a69b043de9cb5eb3d97e0 *t5b/runs#_ablation.sh
=== stray zz files anywhere in the plan dir? === (none)
```

## Concerns

1. **Paths are relative to `$AI`, not to the plan dir.** The brief's example
   `runs/_diff.sh` does not exist (`_diff.sh` lives in the plan directory), so
   the first proof attempt fell into the `NEW (no before-image)` branch and
   copied nothing — which is also why a `NEW` path can never collide with an
   existing snapshot. Proved with the real paths instead. Anyone using `snap`
   should pass `$AI`-relative paths.
2. **Bars are hard-coded constants** (`MIN_WRITTEN = 1880`, `MIN_DISTINCT = 50`)
   matching *this* corpus. A future corpus with different candidate counts will
   abort on BAR1/BAR2 by design rather than silently under-deliver; someone must
   consciously re-derive the bars — they are not read from the plan.
3. `RETROFIT bc3_md5=...` is still print-only (as before); the script does not
   assert the read-only corpus md5. Adding that assertion would be a new gate
   beyond these findings, so it was left alone — but a swapped `commander_bc3.npz`
   would still only show up as a surprising number in the log.
4. The `.tmp.npz` path embeds the PID; a hard kill (`SIGKILL`/power loss)
   between write and replace can leave a stray temp next to the artifact. A
   gate that raises cannot: the `finally` block unlinks it (verified above).
   Not worth handling given this is a one-off offline tool.
