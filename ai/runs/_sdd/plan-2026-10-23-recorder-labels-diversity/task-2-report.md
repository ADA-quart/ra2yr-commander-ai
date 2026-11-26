# Task 2 report — recorder attaches the target's map cell to stored labels

STATUS: DONE_WITH_CONCERNS (functionality complete and green offline; three
deviations from the brief's literal text, all forced by facts in the code — listed in
"Deviations")

Files modified (only these three, plus this report):
- `C:\Projects\hsjj\ai\env\commander_contract_v2.py`
- `C:\Projects\hsjj\ai\env\dagger_commander.py`
- `C:\Projects\hsjj\ai\env\_recorder_payload_test.py`

Not touched: `ai/runs/*` (corpus md5 re-checked after the work, unchanged — see
verification), `train_commander_bc_v2.py`, `merge_commander.py`,
`native_commander_adapter.py`, `eval_commander_v2.py`. No engine, no collection job,
no training job was started. No subagent dispatched.

## 1. What changed

### `env/commander_contract_v2.py` (pure, zero engine/numpy dependency)

- `:9` — import line: `from dataclasses import asdict, dataclass, replace`
  (R1: `@dataclass` is used by `CommanderActionV2`, so `dataclass` must stay).
- `:137-138` — new module constant `CELL_BLOCK = 8` (fine cells per coarse block
  side; `512 / 8 = 64 = CELL_GRID`, the deployed head's grid).
- `:141-162` — `_coarse_block_legal(flat, x, y, size)`: True iff at least one of the
  64 fine cells of the block whose top-left is
  `((y // 8) * 8) * 512 + ((x // 8) * 8)` is legal in the flattened mask. Indexing
  matches the loader exactly: `train_commander_bc_v2.coarse_mask` splits the 512 rows
  into `(64, 8)` and the 512 columns into `(64, 8)` and ORs with `.any(axis=(2, 4))`;
  `train_commander_ppo_v2.py:85` does the same on the PPO side.
- `:165-211` — `label_with_target_cell(action, mask, object_cell)`:
  - returns `action` unchanged when `action.target_cell >= 0` (never overwrites a
    teacher-chosen cell) or `action.target_slot < 0` (no object target to resolve);
  - resolves `x, y = object_cell(int(action.target_slot))` and coerces both with
    `int()` **inside** the same `try`, catching
    `(IndexError, KeyError, TypeError, ValueError)` — a stale/limbo slot indexes the
    SHM object table and must never kill the collection loop;
  - rejects coordinates outside `0..511`;
  - computes `cell = y * 512 + x` and **stores the FINE index** (the loader does the
    coarse-ification; a second one here would down-sample twice);
  - guard = coarse-block legality (R18): attaches if the fine bit is legal, else if
    any fine cell of its 8x8 block is legal, else leaves the label untouched;
  - a missing `mask["target_cell"]` entry is treated as *unconstrained* and the cell
    is attached (see Deviations D3 — this is the brief's literal behaviour and the
    same reading `masked_valid_v2` uses at `:124-125`);
  - returns `replace(action, target_cell=cell)`.

The docstring records why the fine bit is the wrong question: `masked_valid_v2`
(validates the fine bit) is used for `teacher_ok` on the *un-enriched* action, the
policy head is a 64x64 grid (`commander_policy_v2.py:14 CELL_GRID = 64`), and at
deployment the chosen block becomes "the nearest legal fine cell inside the chosen
block" (`eval_commander_v2.py:118-129`).

### `env/dagger_commander.py`

- `:23-25` — import block extended with `label_with_target_cell`.
- `:449-459` — inside `if should_sample and not dead_label:`, immediately before
  `samples.append({...})`:

  ```python
                  record = label_with_target_cell(
                      correction, mask, base._object_cell)
                  samples.append({
                      **obs,
                      "action": record.tuple(),
  ```

  Only the stored tuple changed. Verified in the surrounding code (line numbers as
  they now stand):
  - `:428` `held = held + 1 if correction.tuple() == last_label else 0` — untouched;
  - `:429-432` `should_sample` compares `correction.tuple()` / `learner.tuple()` —
    untouched;
  - `:444` `held = 0`, `:445` `last_label = correction.tuple()` — untouched;
  - `:408` `teacher_ok = (not is_skip) and masked_valid_v2(mask, correction)` —
    computed at `:408`, i.e. **before** any enrichment (`:455`), on the un-enriched
    action;
  - `:409-417` `execute` is assigned from `correction` / `learner`, never from
    `record`, and `adapter.translate(execute, ...)` at `:433` therefore presses the
    identical button;
  - `:293` `_dump()` reads `s["action"]` and writes `label_target_cell = actions[:, 4]`
    (`HEADS` index 4, `:50-51`), so the enriched cell reaches the npz column with no
    further change; the `mask_target_cell` column comes from the unchanged `mask`
    copy at `:460-461`.

  In-scope names at the insertion point (this is the one place the brief is wrong on
  facts, see D2): the mask dict is `mask` (assigned `:323` `mask = adapter.observe()`
  — the v2 mask, `target_cell` length `512*512`, built by
  `native_commander_adapter.build_v2_mask()` `:354-377`); the resolver is
  **`base._object_cell`** (`base = NativeCommanderAdapter(...)` at `:259`, method at
  `native_commander_adapter.py:483-486`, returns fine `(x, y)` =
  `lepton // 256`), and `base`/`mask` are in the same block as the store loop.

### `env/_recorder_payload_test.py`

- `:26-41` — imports through the existing header (`AI`/`sys.path.insert`, then
  production imports; `label_with_target_cell` is imported from
  `env.commander_contract_v2`, not re-duplicated) + `FINE = 512`.
- `:71-95` — comment block with the fine-vs-coarse evidence and the constants
  (`X, Y = 3, 7`, `CELL = 7*512+3`, `SAME_BLOCK = 5*512+2` — same 8x8 block,
  different fine cell; `OTHER_BLOCK = 200*512+100` — a legal cell in another block).
- `:96-107` — `cell_mask()` (as in the brief) and `attack_label()` helper.
- `:109-190` — the cases: (a) `test_object_target_gets_its_cell`,
  (b) `test_fine_bit_illegal_block_legal_still_attaches`,
  (c) `test_whole_block_illegal_leaves_the_label_unchanged`,
  (d) `test_unresolvable_slot_does_not_raise` (all four of IndexError/KeyError/
  TypeError/ValueError), (e) `test_existing_cell_is_never_overwritten`,
  (f) `test_negative_slot_is_unchanged`, plus
  `test_out_of_range_cell_is_unchanged` and
  `test_missing_cell_mask_is_unconstrained` (locks D3).
  Case (b) asserts `got.target_cell == CELL` **and** `not masked_valid_v2(mask, got)`
  — the disagreement is documented as correct, and the guard was *not* weakened to
  make `masked_valid_v2` pass.
  Case (c) asserts both `target_cell == -1` and `got.tuple() == action.tuple()` while
  a legal cell exists elsewhere on the map, so the guard is pinned as per-block, not
  global.
- `:193-210` — `recorder_store_wiring_error(text)`: source-level guard for the trap in
  §"Trap" — requires `record = label_with_target_cell(`, requires
  `"action": record.tuple()`, forbids `"action": correction.tuple()`, and requires
  that `last_label` and the `held` counter still read `correction.tuple()`.
- `:311-327` — `main()` now runs the Task 1 checks (`check_values`, `check_dtype`,
  the ast-based `recorder_wiring_error`) **and** the new cases **and**
  `recorder_store_wiring_error`, then prints `RECORDER_PAYLOAD_TEST OK`.

## 2. Failing-first (Step 1/2), captured before the implementation existed

```
$ cd /c/Projects/hsjj/ai && C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "C:\Projects\hsjj\ai\env\_recorder_payload_test.py", line 27, in <module>
    from env.commander_contract_v2 import (MAP_CELLS, CommanderActionV2,  # noqa: E402
ImportError: cannot import name 'label_with_target_cell' from 'env.commander_contract_v2' (C:\Projects\hsjj\ai\env\commander_contract_v2.py)
EXIT=1
```

Test file was written first and observed failing exactly as the brief predicts; the
implementation came after.

## 3. Verification (all four required commands, plus one extra probe)

```
$ cd /c/Projects/hsjj/ai

$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
exit=0

$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._commander_contract_v2_test
COMMANDER_CONTRACT_V2_OK {'version': 2, 'mode': <CommandMode.MOVE: 1>, 'group': <GroupMode.ALL: 0>, 'unit_slot': -1, 'target_slot': -1, 'target_cell': 17420, 'item_id': -1, 'queue': 0, 'repeat': <RepeatBin.EIGHT: 2>} target_cell 17420
exit=0

$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._commander_teacher_test
ADAPTER_BAN item=G.I. cost=200 money0=2000 money=2000 qfull=0 fails=3
ADAPTER_BAN item=War Miner cost=1400 money0=4500 money=4500 qfull=0 fails=3
COMMANDER_TEACHER_OK
exit=0

$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m py_compile env/commander_contract_v2.py env/dagger_commander.py env/_recorder_payload_test.py
exit=0        (silent, as expected)
```

All three test modules exist and were run; nothing was skipped.

After the last (docstring-only) edit to the test file the set was re-run:

```
$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m env._recorder_payload_test
RECORDER_PAYLOAD_TEST OK
$ C:/Users/Alpha/.conda/envs/ra2ai/python.exe -m py_compile env/commander_contract_v2.py env/dagger_commander.py env/_recorder_payload_test.py
FINAL_ALL_GREEN
```

Extra probe 1 — the guard pinned against the loader's own coarse-ification
(300 random 35%-dense masks, random targets; compares the helper's attach/drop
decision with `coarse_mask(...).any()` legality of the stored cell's block, and
checks the stored value is the fine index):

```
COARSE_EQUIV probe mismatches=0
```

Extra probe 2 — the read-only corpus was not touched (and was never opened with
`allow_pickle=True`; nothing in this task reads it at all):

```
bc3 md5 b4f8e6a31494c67931939811668356bb      (unchanged)
```

## 4. Deviations from the brief (all forced; each checked against code)

1. **R1 (as instructed)**: `:9` keeps `dataclass`. The brief's
   `from dataclasses import asdict, replace` would be an `ImportError` — `@dataclass
   (frozen=True)` decorates `CommanderActionV2` at `:57`.
2. **`base._object_cell`, not `adapter._object_cell`.** The brief and the tasking
   name `adapter._object_cell`, but at `:263` `adapter = NativeCommanderAdapterV2(base)`
   and `NativeCommanderAdapterV2` (`native_commander_adapter.py:1389-1418`) is a thin
   facade that holds `self.adapter` and defines only `observe`/`translate` — no
   `_object_cell` and no `__getattr__` delegation. `adapter._object_cell` would raise
   `AttributeError` on the first sampled ATTACK label *inside the live collection
   loop*, which no offline test can catch and which would kill the Task 5 batch.
   `base` (`:259`) is the `NativeCommanderAdapter` that owns `_object_cell`
   (`native_commander_adapter.py:483-486`) and built this very mask, so its `_objects`
   table is the matching snapshot. Same behaviour the brief intended, real name used.
   `native_commander_adapter.py` is not in my writable set, so I did not add delegation
   to the facade.
3. **Missing `mask["target_cell"]` → attach** (not "leave unchanged"). The tasking
   offered either reading and asked me to state the choice. The brief's own code falls
   through to `replace(...)` when the entry is `None`, and that is also the consistent
   reading of this contract: `masked_valid_v2:123-125` treats an absent head mask as
   unconstrained. In production the entry is never absent (`build_v2_mask` always
   creates it), so this only affects degenerate callers. Pinned by
   `test_missing_cell_mask_is_unconstrained`.
4. **`mode=1` in the brief's tests → `int(CommandMode.ATTACK)` (= 2).** Under this
   enum (`commander_contract.py:19-30`) 1 is `MOVE`, not `ATTACK`; `MOVE` without a
   cell is itself invalid (`validate()` `:88-91`), so the brief's `mode=1` fixtures
   were not the ATTACK shape the task is about, and case (f)/(e) would have been
   testing an already-invalid action. All cases build real ATTACK labels via
   `attack_label()`. (Case (b)'s assertion set is unchanged by this: with `MOVE` the
   fine-bit-illegal case would fail `validate()` for an unrelated reason and stop
   proving the point.)
5. **`int()` coercion moved inside the `try`.** The brief's shape let
   `int(non_int)` escape; the resolver reads raw SHM columns, so a non-int is possible
   and an escaped exception would end the episode.
6. **Extras beyond the brief's four cases**: cases (f)/out-of-range/missing-mask, and
   `recorder_store_wiring_error` (source-level tripwire for the dedup trap). Nothing
   was removed; the Task 1 checks and `main()` structure are intact.

## 5. Self-assessed concerns

- **Nothing in this task is verified in a live game.** The offline suite cannot prove
  that `base._object_cell(slot)` resolves the teacher's `target_slot` in real state
  (`_attack_target` picks slots from the same `_objects` table, so it should), nor
  what share of labels the coarse-block guard keeps. Task 5's batch is the first real
  measurement; the brief's gate is
  `mean(label_target_cell >= 0) >= 0.9 * mean(label_target_slot >= 0)` and
  `distinct(coarse_cell(label_target_cell)) >= 50` per condition npz. If the observed
  rate is low, the suspects are (i) unexplored ground under the target (mask is
  `passable ∧ known`, `native_commander_adapter.py:369-376`) — the coarse-block
  relaxation should already absorb most of that; (ii) index errors from limbo/dead
  slots, which are swallowed silently by design and show up only as "no cell".
- **Silent by design**: every rejection path returns the original label with no log.
  That keeps the loop alive but gives no telemetry. If Task 5's number is below the
  gate, a counter (e.g. `cell_attach_fail` printed with the end-of-episode summary)
  would be the cheap next step — deliberately not added here, since it would touch the
  print contract other tooling parses.
- **A cell-only-vs-slot semantics question**: for `ATTACK`, `translate` →
  `to_v1()` now carries both `target_slot` and `target_x/target_y` (`CommanderActionV2
  .to_v1:102-112` maps `target_cell` → x/y). The stored label is *not* executed, so
  this cannot change behaviour in this recorder; but any future reader that executes a
  stored enriched tuple will hit `NativeCommanderAdapter._attack`, which "reads the
  slot and only falls back to a cell" — consistent, and the reason a dropped cell stays
  correct.
- **Enrichment applies to any action with `target_slot >= 0`**, not only ATTACK (e.g.
  `RETURN` with a slot). That matches the brief's function and cannot produce an
  illegal label — the guard only ever writes a cell inside a legal block — but it does
  mean `label_target_cell >= 0` can slightly exceed the ATTACK count when the Task 5
  gate is computed. Worth knowing before the gate is read as a bug.
- The `py_compile` runs wrote `__pycache__` for the three modules (standard side
  effect; no source files outside the three were modified).
