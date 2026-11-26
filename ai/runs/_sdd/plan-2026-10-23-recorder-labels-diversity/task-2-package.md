# Review package - Task 2 (snapshot diff, no git)

## Files in scope
- env/commander_contract_v2.py
- env/dagger_commander.py
- env/_recorder_payload_test.py

## Diff (unified, with context)

```diff
--- a/env/commander_contract_v2.py
+++ b/env/commander_contract_v2.py
@@ -6,7 +6,7 @@
 """
 from __future__ import annotations
 
-from dataclasses import dataclass, asdict
+from dataclasses import asdict, dataclass, replace
 from enum import IntEnum
 from typing import Any
 
@@ -132,3 +132,80 @@
         elif 0 <= value < len(m) and not int(m[value]):
             return False
     return not action.validate()
+
+
+#: fine-cell side of one coarse block (64 blocks per axis over the 512 grid)
+CELL_BLOCK = 8
+
+
+def _coarse_block_legal(flat, x: int, y: int, size: int) -> bool:
+    """True when the 8x8 block containing `cell` has any legal fine cell.
+
+    This is exactly what the learner is trained on and what the executor can
+    reach: `train_commander_bc_v2.coarse_mask` down-samples the mask with
+    ``.any()``, and `eval_commander_v2` resolves the chosen block to the nearest
+    legal fine cell inside it.  Fine-bit legality is the wrong question -- a
+    unit standing on a masked cell still tells the policy which block to press.
+    """
+    top = ((y // CELL_BLOCK) * CELL_BLOCK) * 512 + \
+        ((x // CELL_BLOCK) * CELL_BLOCK)
+    for dy in range(CELL_BLOCK):
+        row = top + dy * 512
+        if row >= size:
+            break
+        for dx in range(CELL_BLOCK):
+            index = row + dx
+            if index >= size:
+                break
+            if int(flat[index]):
+                return True
+    return False
+
+
+def label_with_target_cell(action: CommanderActionV2, mask: dict[str, Any],
+                           object_cell) -> CommanderActionV2:
+    """Attach the fine map cell of an object target to a recorded label.
+
+    The rule teacher presses ATTACK with `target_slot` only, and the recorder
+    builds `target_cell` from `target_x`/`target_y` -- which no attack branch
+    sets -- so `commander_bc3.npz` holds 2164 attack labels with no cell and
+    145 cell labels that are all one constant.  The cell head therefore carries
+    no information about where an army is sent, and the deployed actor cannot
+    be scored on it.
+
+    Only the stored label is enriched.  The caller keeps `execute`, its
+    `masked_valid_v2` check and its hold-sampling identity on the un-enriched
+    tuple, so the engine sees the same press and one decision is still one
+    label.  The stored value is the FINE index (`y * 512 + x`): the BC loader
+    does the coarse-ification, so coarse-ifying here would down-sample twice.
+
+    A label is left alone when the slot cannot be resolved, when the resolved
+    coordinate leaves the contract map, or when the whole coarse block is
+    illegal -- such a cell is neither supervisable nor reachable, and the
+    adapter resolves the object itself (`_attack` reads the slot and only falls
+    back to a cell), so a slot-only label stays correct.  A missing
+    `mask["target_cell"]` entry is read as "unconstrained", the same way
+    `masked_valid_v2` treats a missing head mask, so the cell is attached.
+    """
+    if action.target_cell >= 0 or action.target_slot < 0:
+        return action
+    try:
+        x, y = object_cell(int(action.target_slot))
+        x, y = int(x), int(y)
+    except (IndexError, KeyError, TypeError, ValueError):
+        return action
+    if not (0 <= x < 512 and 0 <= y < 512):
+        return action
+    cell = y * 512 + x
+    m = mask.get("target_cell")
+    if m is not None:
+        flat = m.reshape(-1) if hasattr(m, "reshape") else m
+        try:
+            size = len(flat)
+        except TypeError:
+            return action
+        if cell >= size:
+            return action
+        if not int(flat[cell]) and not _coarse_block_legal(flat, x, y, size):
+            return action
+    return replace(action, target_cell=cell)
--- a/env/dagger_commander.py
+++ b/env/dagger_commander.py
@@ -21,6 +21,7 @@
 
 from env.commander_contract import CommandMode, CommanderAction  # noqa: E402
 from env.commander_contract_v2 import (CommanderActionV2, RepeatBin,  # noqa: E402
+                                       label_with_target_cell,
                                        masked_valid_v2)
 from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                        CommanderObsConfig)
@@ -445,9 +446,17 @@
                 reason_counts[teacher_decision.reason] += 1
                 reason = "dagger:" + teacher_decision.reason + (
                     ":" + pressed.name if pressed is not None else "")
+                # Only the stored tuple is enriched with the target's map cell:
+                # `execute`, `teacher_ok` and the hold-sampling identity above
+                # all keep using `correction.tuple()`, so the engine sees the
+                # same press and one teacher decision is still one label.  The
+                # resolver is the v1 adapter's (`NativeCommanderAdapterV2` is a
+                # thin facade with no `_object_cell` of its own).
+                record = label_with_target_cell(
+                    correction, mask, base._object_cell)
                 samples.append({
                     **obs,
-                    "action": correction.tuple(),
+                    "action": record.tuple(),
                     "mask": {k: np.asarray(v, dtype=np.int8).copy()
                              for k, v in mask.items()},
                     "reason": reason,
--- a/env/_recorder_payload_test.py
+++ b/env/_recorder_payload_test.py
@@ -10,6 +10,10 @@
 offline under the ra2ai interpreter (numpy/torch/pyra2yr stubs only -- no
 engine, no socket, nothing printed), and `_dump()` itself cannot run without a
 live game, so its wiring is checked against the module's source with `ast`.
+
+The second half covers the `target_cell` enrichment (`label_with_target_cell`):
+the guard, the fine-vs-coarse question, and the one way this change could
+silently corrupt the corpus -- keying the dedup guard on the stored tuple.
 """
 from __future__ import annotations
 
@@ -23,10 +27,18 @@
 AI = Path(__file__).resolve().parents[1]
 sys.path.insert(0, str(AI))
 
+from env.commander_contract import CommandMode  # noqa: E402
+from env.commander_contract_v2 import (MAP_CELLS, CommanderActionV2,  # noqa: E402
+                                       label_with_target_cell,
+                                       masked_valid_v2)
 from env.dagger_commander import outcome_column  # noqa: E402
 
 RECORDER = AI / "env" / "dagger_commander.py"
 OUTCOME_KEY = "episode_outcome"
+# The stored cell is the FINE index (y*512+x); the BC loader is the one that
+# coarse-ifies it (train_commander_bc_v2.coarse_cell), so a helper that stored
+# the coarse index would down-sample twice.
+FINE = 512
 
 
 def check_values() -> None:
@@ -56,6 +68,151 @@
             assert list(data[OUTCOME_KEY]) == list(arr), verdict
 
 
+# ---------------------------------------------------------------------------
+# label_with_target_cell(): the recorder attaches the target object's map cell
+# to the stored label, because the rule teacher presses ATTACK with
+# `target_slot` only and `commander_bc3.npz` has 2164 such labels with
+# target_cell == -1 (the only 145 cell labels in the file are one constant), so
+# the cell head has no supervision at all.
+#
+# The guard is COARSE-BLOCK legality, not fine-bit legality, and that has to be
+# tested explicitly because the two disagree: the deployed head is a 64x64 grid
+# (commander_policy_v2.CELL_GRID), the BC loader down-samples label and mask
+# with `.any()` (train_commander_bc_v2.coarse_cell / coarse_mask), and at
+# deployment the chosen block is resolved to "the nearest legal fine cell inside
+# the chosen block" (eval_commander_v2).  So "this block holds at least one
+# legal fine cell" is the quantity that is both supervisable and executed --
+# even when the target's own fine bit is masked out.  The stored value stays the
+# fine index: a second coarse-ification here would down-sample twice.
+# ---------------------------------------------------------------------------
+
+ATTACK = int(CommandMode.ATTACK)
+X, Y = 3, 7
+CELL = Y * FINE + X              # fine cell index of the target object
+SAME_BLOCK = 5 * FINE + 2        # (x=2, y=5): another fine cell of the same 8x8
+OTHER_BLOCK = 200 * FINE + 100   # legal, but in a different coarse block
+
+
+def cell_mask(legal: set[int]) -> dict:
+    m = np.zeros(MAP_CELLS, dtype=np.int8)
+    for c in legal:
+        m[c] = 1
+    return {"target_cell": m}
+
+
+def attack_label(cell: int = -1, slot: int = 11) -> CommanderActionV2:
+    """The label shape the teacher actually emits: an object target, no cell."""
+    return CommanderActionV2(mode=ATTACK, group=0, target_slot=slot,
+                             target_cell=cell)
+
+
+def test_object_target_gets_its_cell() -> None:
+    # (a) fine cell legal and block legal -> attaches, and the fine bit is legal
+    # so the ordinary contract check agrees too.
+    mask = cell_mask({CELL})
+    got = label_with_target_cell(attack_label(), mask, lambda slot: (X, Y))
+    assert got.target_cell == CELL, got
+    assert got.target_slot == 11, got
+    assert masked_valid_v2(mask, got), got
+
+
+def test_fine_bit_illegal_block_legal_still_attaches() -> None:
+    # (b) the target stands on a cell the mask rejects, but its 8x8 block has a
+    # legal cell: the loader can supervise this label and the executor can reach
+    # it, so it is attached.  `masked_valid_v2` checks the FINE bit and therefore
+    # rejects it -- correct and intended; teacher_ok is computed on the
+    # un-enriched action, and the adapter reads target_slot first, so nothing
+    # executed changes.
+    mask = cell_mask({SAME_BLOCK})
+    action = attack_label()
+    got = label_with_target_cell(action, mask, lambda slot: (X, Y))
+    assert got.target_cell == CELL, got
+    assert not masked_valid_v2(mask, got), got
+
+
+def test_whole_block_illegal_leaves_the_label_unchanged() -> None:
+    # (c) no legal fine cell anywhere in the block: nothing to teach and nothing
+    # to execute, so the label stays slot-only.
+    mask = cell_mask({OTHER_BLOCK})
+    action = attack_label()
+    got = label_with_target_cell(action, mask, lambda slot: (X, Y))
+    assert got.target_cell == -1, got
+    assert got.tuple() == action.tuple(), got
+
+
+def test_unresolvable_slot_does_not_raise() -> None:
+    # (d) a stale/limbo slot must not kill the collection loop: `_object_cell`
+    # indexes the SHM object table, so out-of-range is an IndexError, and a
+    # missing key or a non-int slot is equally possible.
+    for exc in (IndexError, KeyError, TypeError, ValueError):
+        def boom(slot: int, exc=exc):
+            raise exc(slot)
+
+        action = attack_label(slot=999)
+        got = label_with_target_cell(action, cell_mask({CELL}), boom)
+        assert got.target_cell == -1, exc
+        assert got.tuple() == action.tuple(), exc
+
+
+def test_existing_cell_is_never_overwritten() -> None:
+    # (e) a cell the teacher already chose is its own answer.
+    action = attack_label(cell=42)
+    got = label_with_target_cell(action, cell_mask({CELL}),
+                                 lambda slot: (X, Y))
+    assert got.target_cell == 42, got
+
+
+def test_negative_slot_is_unchanged() -> None:
+    # (f) NOOP / economy labels carry no object target at all.
+    action = CommanderActionV2(mode=int(CommandMode.PRODUCE), group=0,
+                               item_id=7)
+    got = label_with_target_cell(action, cell_mask({CELL}),
+                                 lambda slot: (X, Y))
+    assert got.target_cell == -1, got
+    assert got.tuple() == action.tuple(), got
+
+
+def test_out_of_range_cell_is_unchanged() -> None:
+    action = attack_label()
+    for xy in ((600, 3), (-1, -1), (3, 512)):
+        got = label_with_target_cell(action, cell_mask({CELL}),
+                                     lambda slot, xy=xy: xy)
+        assert got.target_cell == -1, xy
+
+
+def test_missing_cell_mask_is_unconstrained() -> None:
+    # A head with no mask entry is "unconstrained" everywhere else in this
+    # contract (`masked_valid_v2` skips it), so the helper attaches rather than
+    # dropping a cell it cannot verify.  The recorder's mask always carries
+    # target_cell, so this is the degenerate-caller branch only.
+    action = attack_label()
+    got = label_with_target_cell(action, {}, lambda slot: (X, Y))
+    assert got.target_cell == CELL, got
+
+
+def recorder_store_wiring_error(text: str) -> str | None:
+    """None when the recorder enriches only the stored tuple.
+
+    The identity of the dedup guard (`should_sample` / `last_label` /
+    `held = 0`), `teacher_ok` and the executed action must all keep using the
+    un-enriched `correction.tuple()`: an enemy unit that moves one cell per
+    decision changes the cell, so sampling the store's tuple would make
+    `should_sample` always true and blow the corpus up to one label per
+    decision while silently keeping every duplicate.
+    """
+    if "record = label_with_target_cell(" not in text:
+        return "recorder does not build an enriched record"
+    if '"action": record.tuple()' not in text:
+        return 'recorder does not store "action": record.tuple()'
+    if '"action": correction.tuple()' in text:
+        return "recorder still stores the un-enriched correction tuple"
+    if "last_label = correction.tuple()" not in text:
+        return "recorder no longer keys last_label on the un-enriched tuple"
+    if "held = held + 1 if correction.tuple() == last_label" not in text:
+        return "recorder no longer keys the hold counter on the un-enriched tuple"
+    return None
+
+
 def _subscript_key(target: ast.expr) -> str | None:
     """The string key of a `payload["..."]` subscript, else None."""
     if not isinstance(target, ast.Subscript):
@@ -154,7 +311,18 @@
 def main() -> int:
     check_values()
     check_dtype()
-    error = recorder_wiring_error(RECORDER.read_text(encoding="utf-8"))
+    test_object_target_gets_its_cell()
+    test_fine_bit_illegal_block_legal_still_attaches()
+    test_whole_block_illegal_leaves_the_label_unchanged()
+    test_unresolvable_slot_does_not_raise()
+    test_existing_cell_is_never_overwritten()
+    test_negative_slot_is_unchanged()
+    test_out_of_range_cell_is_unchanged()
+    test_missing_cell_mask_is_unconstrained()
+    text = RECORDER.read_text(encoding="utf-8")
+    error = recorder_wiring_error(text)
+    assert error is None, error
+    error = recorder_store_wiring_error(text)
     assert error is None, error
     print("RECORDER_PAYLOAD_TEST OK", flush=True)
     return 0
```
