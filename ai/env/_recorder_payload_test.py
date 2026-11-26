"""Offline check of the recorder's label columns.

`_dump()` rebuilds the whole payload from `samples` on every call (it re-saves
every 200 decisions so a teardown crash cannot swallow an episode), so the save
that follows the terminal edge re-stamps the rows written before it.  That is
the reason the outcome fix is one expression, and the reason it is worth a test.

The column builder is imported from the recorder rather than copied here: a
copy can only ever verify itself.  `env/dagger_commander.py` imports clean
offline under the ra2ai interpreter (numpy/torch/pyra2yr stubs only -- no
engine, no socket, nothing printed), and `_dump()` itself cannot run without a
live game, so its wiring is checked against the module's source with `ast`.

The second half covers the `target_cell` enrichment (`label_with_target_cell`):
the guard, the fine-vs-coarse question, and the one way this change could
silently corrupt the corpus -- keying the dedup guard on the stored tuple.
"""
from __future__ import annotations

import ast
import io
import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode  # noqa: E402
from env.commander_contract_v2 import (MAP_CELLS, CommanderActionV2,  # noqa: E402
                                       label_with_target_cell,
                                       masked_valid_v2)
from env.dagger_commander import outcome_column  # noqa: E402

RECORDER = AI / "env" / "dagger_commander.py"
OUTCOME_KEY = "episode_outcome"
# The stored cell is the FINE index (y*512+x); the BC loader is the one that
# coarse-ifies it (train_commander_bc_v2.coarse_cell), so a helper that stored
# the coarse index would down-sample twice.
FINE = 512


def check_values() -> None:
    assert list(outcome_column(3, "win")) == ["win"] * 3
    assert list(outcome_column(3, "loss")) == ["loss"] * 3
    # A killed or truncated episode (rc=5/6 retry, the env3 ep4 shard that
    # stopped at 200 rows) must stay honestly unknown, not be guessed.
    assert list(outcome_column(2, "-")) == ["unknown"] * 2
    assert list(outcome_column(1, "stall")) == ["unknown"]


def check_dtype() -> None:
    """Fixed-width unicode, never object.

    The corpus is read with `np.load(..., allow_pickle=False)` everywhere, so
    an object column would push every reader onto the pickle path -- an
    arbitrary-code-execution surface on a data file -- or break it outright.
    Both branches are covered: the real verdict and the "unknown" fallback.
    """
    for verdict in ("win", "-"):
        arr = outcome_column(2, verdict)
        assert arr.dtype.kind == "U", (verdict, arr.dtype)
        buf = io.BytesIO()
        np.savez_compressed(buf, **{OUTCOME_KEY: arr})
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as data:
            assert list(data[OUTCOME_KEY]) == list(arr), verdict


# ---------------------------------------------------------------------------
# label_with_target_cell(): the recorder attaches the target object's map cell
# to the stored label, because the rule teacher presses ATTACK with
# `target_slot` only and `commander_bc3.npz` has 2164 such labels with
# target_cell == -1 (the only 145 cell labels in the file are one constant), so
# the cell head has no supervision at all.
#
# The guard is COARSE-BLOCK legality, not fine-bit legality, and that has to be
# tested explicitly because the two disagree: the deployed head is a 64x64 grid
# (commander_policy_v2.CELL_GRID), the BC loader down-samples label and mask
# with `.any()` (train_commander_bc_v2.coarse_cell / coarse_mask), and at
# deployment the chosen block is resolved to "the nearest legal fine cell inside
# the chosen block" (eval_commander_v2).  So "this block holds at least one
# legal fine cell" is the quantity that is both supervisable and executed --
# even when the target's own fine bit is masked out.  The stored value stays the
# fine index: a second coarse-ification here would down-sample twice.
# ---------------------------------------------------------------------------

ATTACK = int(CommandMode.ATTACK)
X, Y = 3, 7
CELL = Y * FINE + X              # fine cell index of the target object
SAME_BLOCK = 5 * FINE + 2        # (x=2, y=5): another fine cell of the same 8x8
OTHER_BLOCK = 200 * FINE + 100   # legal, but in a different coarse block

# Everything above sits in coarse block (0, 0), which is self-symmetric under an
# exchange of the two axes, so a `_coarse_block_legal` that swaps its row and
# column terms (`top = ((x // 8) * 8) * 512 + ((y // 8) * 8)`) passes every one
# of those fixtures.  This pair is off the diagonal: target (13, 27) is block
# column 1 / block row 3, and the exchanged target (27, 13) is block column 3 /
# block row 1 -- different blocks, so one attaches and the other must not.
DIAG_X, DIAG_Y = 13, 27
DIAG_CELL = DIAG_Y * FINE + DIAG_X                    # 13837, the stored index
PROBE_X, PROBE_Y = 10, 25                             # block col 1 / row 3 too
DIAG_PROBE = PROBE_Y * FINE + PROBE_X                 # 12810, the only legal bit
MIRROR_X, MIRROR_Y = DIAG_Y, DIAG_X                   # (27, 13): col 3 / row 1
MIRROR_CELL = MIRROR_Y * FINE + MIRROR_X              # 6683

# `x = 512` is off the map on the x axis only, and the point of this fixture is
# that `y * 512 + x` does not leave the array: (512, 3) aliases the real cell
# (0, 4).  So a loosened bound (`x < 513`) finds a legal bit at the aliased
# index and stores a wrong cell -- and y = 512 alone cannot catch that, because
# `512 * 512 + y` is already past the end and the size guard rejects it.
EDGE_X, EDGE_Y = 512, 3
EDGE_ALIAS = EDGE_Y * FINE + EDGE_X       # 2048, what the mutant would store
ROW4_X0 = 4 * FINE + 0                    # 2048: the legal cell it lands on


def cell_mask(legal: set[int]) -> dict:
    m = np.zeros(MAP_CELLS, dtype=np.int8)
    for c in legal:
        m[c] = 1
    return {"target_cell": m}


def attack_label(cell: int = -1, slot: int = 11) -> CommanderActionV2:
    """The label shape the teacher actually emits: an object target, no cell."""
    return CommanderActionV2(mode=ATTACK, group=0, target_slot=slot,
                             target_cell=cell)


def test_object_target_gets_its_cell() -> None:
    # (a) fine cell legal and block legal -> attaches, and the fine bit is legal
    # so the ordinary contract check agrees too.
    mask = cell_mask({CELL})
    got = label_with_target_cell(attack_label(), mask, lambda slot: (X, Y))
    assert got.target_cell == CELL, got
    assert got.target_slot == 11, got
    assert masked_valid_v2(mask, got), got


def test_fine_bit_illegal_block_legal_still_attaches() -> None:
    # (b) the target stands on a cell the mask rejects, but its 8x8 block has a
    # legal cell: the loader can supervise this label and the executor can reach
    # it, so it is attached.  `masked_valid_v2` checks the FINE bit and therefore
    # rejects it -- correct and intended; teacher_ok is computed on the
    # un-enriched action, and the adapter reads target_slot first, so nothing
    # executed changes.
    mask = cell_mask({SAME_BLOCK})
    action = attack_label()
    got = label_with_target_cell(action, mask, lambda slot: (X, Y))
    assert got.target_cell == CELL, got
    assert not masked_valid_v2(mask, got), got


def test_whole_block_illegal_leaves_the_label_unchanged() -> None:
    # (c) no legal fine cell anywhere in the block: nothing to teach and nothing
    # to execute, so the label stays slot-only.
    mask = cell_mask({OTHER_BLOCK})
    action = attack_label()
    got = label_with_target_cell(action, mask, lambda slot: (X, Y))
    assert got.target_cell == -1, got
    assert got.tuple() == action.tuple(), got


def test_unresolvable_slot_does_not_raise() -> None:
    # (d) a stale/limbo slot must not kill the collection loop: `_object_cell`
    # indexes the SHM object table, so out-of-range is an IndexError, and a
    # missing key or a non-int slot is equally possible.
    for exc in (IndexError, KeyError, TypeError, ValueError):
        def boom(slot: int, exc=exc):
            raise exc(slot)

        action = attack_label(slot=999)
        got = label_with_target_cell(action, cell_mask({CELL}), boom)
        assert got.target_cell == -1, exc
        assert got.tuple() == action.tuple(), exc


def test_existing_cell_is_never_overwritten() -> None:
    # (e) a cell the teacher already chose is its own answer.
    action = attack_label(cell=42)
    got = label_with_target_cell(action, cell_mask({CELL}),
                                 lambda slot: (X, Y))
    assert got.target_cell == 42, got


def test_negative_slot_is_unchanged() -> None:
    # (f) NOOP / economy labels carry no object target at all.
    action = CommanderActionV2(mode=int(CommandMode.PRODUCE), group=0,
                               item_id=7)
    got = label_with_target_cell(action, cell_mask({CELL}),
                                 lambda slot: (X, Y))
    assert got.target_cell == -1, got
    assert got.tuple() == action.tuple(), got


def test_out_of_range_cell_is_unchanged() -> None:
    action = attack_label()
    for xy in ((600, 3), (-1, -1), (3, 512), (512, 3)):
        got = label_with_target_cell(action, cell_mask({CELL}),
                                     lambda slot, xy=xy: xy)
        assert got.target_cell == -1, xy


def test_off_diagonal_block_attaches_with_y_first() -> None:
    """M-A: the block probe must not survive swapping the row and column terms.

    The target is (13, 27) -> block column 1, block row 3, fine index 13837.  The
    only legal fine cell is (10, 25), which shares that block but differs from
    the target on BOTH axes, so it can only be found by a probe that puts the
    y term in the 512-strided position.  With `top = ((x // 8) * 8) * 512 +
    ((y // 8) * 8)` the probe reads block column 3 / block row 1 instead, finds
    nothing legal, and the cell is never attached -- which is exactly what every
    in-block-(0,0) fixture above is blind to.
    """
    action = attack_label()
    got = label_with_target_cell(action, cell_mask({DIAG_PROBE}),
                                 lambda slot: (DIAG_X, DIAG_Y))
    assert got.target_cell == DIAG_CELL, got
    assert DIAG_CELL == 27 * FINE + 13 == 13837, DIAG_CELL
    assert got.tuple() != action.tuple(), got


def test_axes_exchanged_target_is_a_different_block() -> None:
    """M-A mirror negative: the same legal cell, the target's axes exchanged.

    (27, 13) is block column 3 / block row 1 and the only legal cell, (10, 25),
    is in block column 1 / row 3, so nothing in the target's own block is legal
    and the label stays slot-only.  The swapped probe reads the exchanged window
    y = 24..31, x = 8..15 -- which is exactly where (10, 25) sits -- so it finds a
    legal bit and attaches 6683: this fixture fails under the same mutant, from
    the opposite side of the diagonal.
    """
    action = attack_label()
    got = label_with_target_cell(action, cell_mask({DIAG_PROBE}),
                                 lambda slot: (MIRROR_X, MIRROR_Y))
    assert got.target_cell == -1, got
    assert got.tuple() == action.tuple(), got
    assert MIRROR_CELL == 13 * FINE + 27 == 6683, MIRROR_CELL


def test_target_slot_zero_is_a_legal_object_row() -> None:
    """M-C: the guard is `target_slot < 0`, not `<= 0`.

    Row 0 of the object table is a real target, so `if action.target_slot <= 0:
    return action` looks harmless and is not -- it silently drops the cell label
    for every target on the first row.
    """
    action = attack_label(slot=0)
    got = label_with_target_cell(action, cell_mask({CELL}),
                                 lambda slot: (X, Y))
    assert got.target_cell == CELL, got
    assert got.target_slot == 0, got


def test_x_at_the_array_width_is_not_aliased_into_the_next_row() -> None:
    """M-C: the axis bound needs a fixture at x == 512 with a legal alias.

    `not (0 <= x < 513 and 0 <= y < 513)` only survives because no other
    fixture lands on the width.  (512, 3) is off the map, yet its index
    `3 * 512 + 512` = 2048 is the index of the legal cell (0, 4), so a loosened
    bound reads that bit and stores an aliased cell.  The mask deliberately makes
    (0, 4) legal: only the axis check can reject it, the mask cannot.
    """
    action = attack_label()
    assert EDGE_ALIAS == ROW4_X0 == 2048, (EDGE_ALIAS, ROW4_X0)
    got = label_with_target_cell(action, cell_mask({ROW4_X0}),
                                 lambda slot: (EDGE_X, EDGE_Y))
    assert got.target_cell == -1, got
    assert got.tuple() == action.tuple(), got


def test_missing_cell_mask_is_unconstrained() -> None:
    # A head with no mask entry is "unconstrained" everywhere else in this
    # contract (`masked_valid_v2` skips it), so the helper attaches rather than
    # dropping a cell it cannot verify.  The recorder's mask always carries
    # target_cell, so this is the degenerate-caller branch only.
    action = attack_label()
    got = label_with_target_cell(action, {}, lambda slot: (X, Y))
    assert got.target_cell == CELL, got


# The locals that answer "is this the same decision as the last one?", plus the
# validity flag that gates them.  None of them may see the enriched record.
IDENTITY_TARGETS = ("held", "last_label", "should_sample", "teacher_ok")
# The action objects whose `tuple()` the identity is allowed to read.  `execute`
# is `learner` or `correction`; `record` is the only enriched one and is absent.
UNENRICHED_TUPLES = ("correction", "execute", "learner")
ENRICH_CALLEE = "label_with_target_cell"


def _tuple_receiver(node: ast.AST) -> str | None:
    """The base name of a bare `<name>.tuple()` call, else None."""
    if (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "tuple"
            and not node.args and not node.keywords
            and isinstance(node.func.value, ast.Name)):
        return node.func.value.id
    return None


def _name_ids(node: ast.AST) -> set:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _enriched_locals(tree: ast.AST, text: str) -> set:
    """Names bound by `x = label_with_target_cell(...)`: the enriched tuple."""
    out = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and _source(node.value.func, text).split(".")[-1]
                == ENRICH_CALLEE):
            out.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return out


def _store_slots(tree: ast.AST) -> set:
    """Value nodes written under the `"action"` column, by object identity."""
    slots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant) and key.value == "action"
                        and value is not None):
                    slots.add(id(value))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if _subscript_key(target) == "action":
                    slots.add(id(node.value))
    return slots


def recorder_store_wiring_error(text: str) -> str | None:
    """None when the recorder enriches only the stored tuple.

    The identity of the dedup guard (`should_sample` / `last_label` / the `held`
    counter), `teacher_ok` and the executed action must all keep using the
    un-enriched `correction.tuple()`: an enemy unit that moves one cell per
    decision changes the cell, so sampling the store's tuple would make
    `should_sample` always true and blow the corpus up to one label per
    decision while silently keeping every duplicate.

    Pinning `held` and `last_label` alone is not enough, because the guard has a
    THIRD comparison -- `correction.tuple() != last_label` inside `should_sample`
    -- and rewriting that one alone explodes the corpus.  So this is an `ast`
    pass over the recorder source with three requirements: every comparison
    against `last_label` reads `correction.tuple()` (and there are at least the
    two of them), the identity locals never mention the enriched local, and the
    enriched `.tuple()` is read in exactly one place -- the stored `"action"`
    value.  The enriched local's name is taken from the `label_with_target_cell`
    assignment rather than hardcoded, so a rename cannot hide it.
    """
    if "record = label_with_target_cell(" not in text:
        return "recorder does not build an enriched record"
    if '"action": record.tuple()' not in text:
        return 'recorder does not store "action": record.tuple()'
    if '"action": correction.tuple()' in text:
        return "recorder still stores the un-enriched correction tuple"
    if "last_label = correction.tuple()" not in text:
        return "recorder no longer keys last_label on the un-enriched tuple"
    if "held = held + 1 if correction.tuple() == last_label" not in text:
        return "recorder no longer keys the hold counter on the un-enriched tuple"

    tree = ast.parse(text)
    enriched = _enriched_locals(tree, text)
    if not enriched:
        return "recorder binds the enriched label to no local"
    where = ", ".join(sorted(enriched))

    # 1. the enriched tuple is read nowhere but the store.
    slots = _store_slots(tree)
    for node in ast.walk(tree):
        base = _tuple_receiver(node)
        if base in enriched and id(node) not in slots:
            return ('the enriched %s.tuple() at line %d reaches something other '
                    'than the stored "action" row; the sampling identity must '
                    'keep reading the un-enriched tuple'
                    % (base, getattr(node, "lineno", 0)))

    # 2. every comparison against last_label reads correction.tuple().
    guarded = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        operands = [node.left] + list(node.comparators)
        keys = [o for o in operands
                if isinstance(o, ast.Name) and o.id == "last_label"]
        if not keys:
            continue
        guarded += 1
        others = [o for o in operands if not any(o is k for k in keys)]
        if not any(_tuple_receiver(o) == "correction" for o in others):
            return ("the dedup comparison at line %d (%s) does not read "
                    "correction.tuple(); keying it on the enriched %s makes "
                    "should_sample fire on every decision"
                    % (node.lineno, _source(node, text), where))
        for other in others:
            hit = _name_ids(other) & enriched
            if hit:
                return ("the dedup comparison at line %d reads the enriched %s"
                        % (node.lineno, ", ".join(sorted(hit))))
    if guarded < 2:
        return ("the recorder has %d comparison(s) against last_label; the hold "
                "counter and the should_sample guard must both key it on "
                "correction.tuple()" % guarded)

    # 3. the identity locals never touch the enriched tuple.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
        targets &= set(IDENTITY_TARGETS)
        if not targets:
            continue
        name = sorted(targets)[0]
        hit = _name_ids(node.value) & enriched
        if hit:
            return ("`%s` at line %d is computed from the enriched %s: the "
                    "sampling identity must stay on the un-enriched tuple"
                    % (name, node.lineno, ", ".join(sorted(hit))))
        for sub in ast.walk(node.value):
            base = _tuple_receiver(sub)
            if base is not None and base not in UNENRICHED_TUPLES:
                return ("`%s` at line %d reads %s.tuple(); the sampling identity "
                        "may only read %s"
                        % (name, node.lineno, base, ", ".join(UNENRICHED_TUPLES)))
    return None


def _subscript_key(target: ast.expr) -> str | None:
    """The string key of a `payload["..."]` subscript, else None."""
    if not isinstance(target, ast.Subscript):
        return None
    node = target.slice
    if isinstance(node, ast.Index):  # python < 3.9
        node = node.value
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _source(node: ast.AST, text: str) -> str:
    seg = ast.get_source_segment(text, node)
    if seg is None:
        seg = ast.unparse(node)
    return " ".join(seg.split())


def _dump_node(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "_dump"):
            return node
    raise AssertionError("dagger_commander.py no longer defines _dump()")


def _outcome_stores(dump: ast.AST, text: str) -> list:
    """(lineno, stored expression) for every write under the outcome key.

    Both spellings count -- `payload["episode_outcome"] = ...` and a
    `"episode_outcome": ...` entry of a dict literal -- so restyling the
    payload build does not blind the check.
    """
    stores = []
    for node in ast.walk(dump):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if _subscript_key(target) == OUTCOME_KEY:
                    stores.append((node.lineno, node.value))
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant)
                        and key.value == OUTCOME_KEY and value is not None):
                    stores.append((getattr(node, "lineno", 0), value))
    return stores


def recorder_wiring_error(text: str) -> str | None:
    """None when `_dump()` provably writes the outcome column.

    Takes the recorder source as text so a deleted/altered write can be fed to
    it without touching the shipped file.
    """
    dump = _dump_node(ast.parse(text))
    stores = _outcome_stores(dump, text)
    if not stores:
        return "_dump() never stores payload[%r]" % OUTCOME_KEY
    for lineno, value in stores:
        if not isinstance(value, ast.Call):
            return ("payload[%r] at line %d is not built by a call"
                    % (OUTCOME_KEY, lineno))
        callee = _source(value.func, text).split(".")[-1]
        if callee != "outcome_column":
            return ("payload[%r] at line %d is built by %s(), not "
                    "outcome_column()" % (OUTCOME_KEY, lineno, callee))
        positional = list(value.args)
        keywords = {kw.arg: kw.value for kw in value.keywords if kw.arg}
        rows = keywords.get("n")
        if rows is None and positional:
            rows = positional[0]
        verdict = keywords.get("verdict")
        if verdict is None and len(positional) > 1:
            verdict = positional[1]
        if rows is None or verdict is None:
            return ("payload[%r] at line %d must pass both the row count and "
                    "the verdict" % (OUTCOME_KEY, lineno))
        rows_text = _source(rows, text)
        verdict_text = _source(verdict, text)
        if ("len(" not in rows_text.replace(" ", "")
                or "samples" not in rows_text):
            return ("payload[%r] row count at line %d is %r, not "
                    "len(samples)" % (OUTCOME_KEY, lineno, rows_text))
        if "term_verdict" not in verdict_text:
            return ("payload[%r] verdict at line %d is %r, not term_verdict"
                    % (OUTCOME_KEY, lineno, verdict_text))
    saves = [node.lineno for node in ast.walk(dump)
             if isinstance(node, ast.Call)
             and _source(node.func, text).split(".")[-1] == "savez_compressed"]
    if saves and min(saves) < max(lineno for lineno, _ in stores):
        return ("payload[%r] is written after np.savez_compressed(), so it "
                "never reaches the file" % OUTCOME_KEY)
    return None


def main() -> int:
    check_values()
    check_dtype()
    test_object_target_gets_its_cell()
    test_fine_bit_illegal_block_legal_still_attaches()
    test_whole_block_illegal_leaves_the_label_unchanged()
    test_unresolvable_slot_does_not_raise()
    test_existing_cell_is_never_overwritten()
    test_negative_slot_is_unchanged()
    test_out_of_range_cell_is_unchanged()
    test_off_diagonal_block_attaches_with_y_first()
    test_axes_exchanged_target_is_a_different_block()
    test_target_slot_zero_is_a_legal_object_row()
    test_x_at_the_array_width_is_not_aliased_into_the_next_row()
    test_missing_cell_mask_is_unconstrained()
    text = RECORDER.read_text(encoding="utf-8")
    error = recorder_wiring_error(text)
    assert error is None, error
    error = recorder_store_wiring_error(text)
    assert error is None, error
    print("RECORDER_PAYLOAD_TEST OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
