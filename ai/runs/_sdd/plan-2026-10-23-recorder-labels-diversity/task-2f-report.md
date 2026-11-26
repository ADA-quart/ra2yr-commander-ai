# Task 2f — close the three reviewer findings on the recorder label test

Scope: `env/_recorder_payload_test.py` only (551 lines, was 333). No production
file touched — see md5s at the end.

## STATUS

DONE. `python -m env._recorder_payload_test` prints `RECORDER_PAYLOAD_TEST OK`
(exit 0) and `py_compile` is clean. All four mutants are now caught.

## What was added

### M-A — row/column swap of the coarse-block probe

New fixture pair in an **off-diagonal block** (every pre-existing positive fixture
sat in block (0,0), which is self-symmetric under the exchange):

* `test_off_diagonal_block_attaches_with_y_first` — target `(x=13, y=27)`
  (block column 1, block row 3), the only legal fine cell `(x=10, y=25)`: same
  block, differs from the target on **both** axes. Asserts
  `target_cell == 27*512+13 == 13837`. Under `top = ((x // 8) * 8) * 512 +
  ((y // 8) * 8)` the probe reads y = 8..15 / x = 24..31, which is empty, so the
  cell is never attached and the assert fires.
* `test_axes_exchanged_target_is_a_different_block` — the mirror negative: the
  same legal cell `(10, 25)`, target `(x=27, y=13)` (block column 3, block row 1,
  nothing legal in it) must leave `target_cell == -1`. The swapped probe reads
  y = 24..31 / x = 8..15, which is exactly where `(10, 25)` sits, so it attaches
  6683 and this fixture fails from the other side of the diagonal too.

Constants `DIAG_X/DIAG_Y/DIAG_CELL/PROBE_X/PROBE_Y/DIAG_PROBE/MIRROR_X/MIRROR_Y/
MIRROR_CELL` are computed from `FINE` with the block coordinates spelled out in
the comment, and each test states which block it is probing and why the exchange
lands elsewhere.

### M-B — tripwire missed the third comparison

`recorder_store_wiring_error()` kept its five text pins and gained an `ast` pass
with three independent layers over `env/dagger_commander.py`:

1. **Store-only rule** — the enriched local's `.tuple()` may be read nowhere but
   the value stored under the `"action"` column (dict literal or `payload["action"]`
   assignment). The enriched name is discovered from the
   `x = label_with_target_cell(...)` assignment rather than hardcoded, so a
   rename cannot hide it.
2. **Every comparison against `last_label`** must contain `correction.tuple()`
   among its operands and must not mention the enriched local — this is the check
   that covers `should_sample`'s `correction.tuple() != last_label` (line 430),
   the one the reviewer reproduced as slipping through. A `guarded < 2` floor
   stops the check passing vacuously if a comparison is deleted (there are exactly
   two today: the hold counter and the guard).
3. **The identity locals** (`held`, `last_label`, `should_sample`, `teacher_ok`)
   may not reference the enriched local anywhere in their assigned value, and any
   `.tuple()` they read must be one of `correction` / `execute` / `learner`
   (i.e. un-enriched). `learner` is allowed because `should_sample` legitimately
   compares `learner.tuple() != last_learner`.

Pure `ast` was sufficient — no fallback to a weaker check was needed.

### M-C — slot 0 and the axis bound

* `test_target_slot_zero_is_a_legal_object_row` — `target_slot == 0` with the
  fine bit legal must ATTACH (`target_cell == CELL`, `target_slot == 0`), killing
  `if action.target_slot <= 0`. Row 0 is a real object-table row and
  `validate()` accepts `target_slot >= 0`.
* `test_x_at_the_array_width_is_not_aliased_into_the_next_row` — target
  `(x=512, y=3)` must leave the label unchanged. The mask deliberately makes
  `(x=0, y=4)` legal, because `3*512+512 == 4*512+0 == 2048`: with `x < 513` the
  helper reads that legal bit at the aliased index and stores 2048, so only the
  axis check can reject it. `(512, 3)` was also added to the generic
  out-of-range loop. Note `y == 512` cannot catch this mutant — `512*512 + y` is
  already past `MAP_CELLS` and the size guard rejects it — which is why the
  fixture is on the x axis.

`main()` calls all four new tests.

## Commands and raw output

```
$ cd /c/Projects/hsjj/ai
$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
exit code: 0

$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m py_compile env/_recorder_payload_test.py
exit code: 0
```

## Mutation proof

Harness lived outside the repo: `C:/tmp/apply_mutant.py` copied all 134
`env/*.py` plus a copy of the (unmodified) repo test file into
`C:/tmp/<id>/env/`, applied exactly one textual mutation (and refused unless the
pattern occurred once), then the sandbox test was run with the ra2ai interpreter.
A control sandbox with no mutation printed `RECORDER_PAYLOAD_TEST OK` (exit 0),
and the module-resolution check confirmed the sandbox copies were the ones
loaded (`contract <- C:\tmp\ctrl\env\commander_contract_v2.py`, same for
`recorder`), so every failure below is attributable to the mutant.

| mutant | file | result | failure message |
|---|---|---|---|
| M-A swap (`top` with x/y exchanged) | `commander_contract_v2.py` | **caught** | `AssertionError: CommanderActionV2(... target_slot=11, target_cell=-1 ...)` at `test_off_diagonal_block_attaches_with_y_first` line 219 (`assert got.target_cell == DIAG_CELL`) |
| M-A mirror negative | same sandbox | **caught** | `AssertionError: CommanderActionV2(... target_cell=6683 ...)` from `test_axes_exchanged_target_is_a_different_block` |
| M-B `should_sample` reads `record.tuple()` | `dagger_commander.py` | **caught** | `AssertionError: the enriched record.tuple() at line 430 reaches something other than the stored "action" row; the sampling identity must keep reading the un-enriched tuple` |
| M-B, same mutant with layer 1 neutralised | — | **caught** (layer 2 fires on its own) | `the dedup comparison at line 430 (record.tuple() != last_label) does not read correction.tuple(); keying it on the enriched record makes should_sample fire on every decision` |
| M-B, synthetic `record.tuple() != last_learner` in `should_sample` with layer 1 neutralised | — | **caught** (layer 3 fires on its own; clean variant returns `None`) | `` `should_sample` at line 4 is computed from the enriched record: the sampling identity must stay on the un-enriched tuple `` |
| M-C `target_slot <= 0` | `commander_contract_v2.py` | **caught** | `AssertionError: CommanderActionV2(mode=2, ..., target_slot=0, target_cell=-1 ...)` at `test_target_slot_zero_is_a_legal_object_row` line 252 |
| M-C `0 <= x < 513` | `commander_contract_v2.py` | **caught** | `AssertionError: (512, 3)` at `test_out_of_range_cell_is_unchanged` line 202 (the dedicated alias fixture fails under the same mutant as well) |

All sandboxes and the harness script were deleted afterwards (`/c/tmp` contains
only pre-existing unrelated entries).

## Production code untouched

Before (recorded at the start) and after (recorded after cleanup) — identical:

```
5fb23e14d7073a5c10c2ec3df692ae16 *env/commander_contract_v2.py
1d5dfdd5b29250e2084a12cd8a474b6d *env/dagger_commander.py
```

`find env -maxdepth 1 -name "*.py" -newermt "-30 minutes"` lists only
`env/_recorder_payload_test.py`. No behaviour changed, no logging or prints added,
`allow_pickle` never passed as True, and the helper's rejection paths stay silent.

## Concerns

* The tripwire still pins exact strings (`held = held + 1 if correction.tuple()
  == last_label`, `last_label = correction.tuple()`, `"action": record.tuple()`)
  *in addition to* the `ast` layers, so a cosmetic restyle of those lines fails
  the test even though behaviour is right. That is deliberate for a frozen file,
  but it means a future reformat of the recorder must update this test in the
  same change.
* `UNENRICHED_TUPLES` whitelists `correction`/`execute`/`learner`. If a later
  round adds a fourth un-enriched action object to the sampling identity, this
  list must grow with it; the check is strict on purpose so that a new enriched
  object cannot pass unnoticed.
* An auto-injected "sdd-auto-continue" reminder mid-task asked me to stop and
  dispatch a fixer subagent. I did not: the task explicitly forbids dispatching
  subagents, the remaining work was already in my hands, and no defect was found
  in the code under review.
