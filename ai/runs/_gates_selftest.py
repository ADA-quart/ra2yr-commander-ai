"""Offline self-test for `runs/_check_corpus_gates.py` (no engine, CPU only).

Why this exists: a collection batch costs ~70 minutes of native engine time, and
the gates decide whether the corpus may enter training.  If a gate mis-reads a
column (wrong key, wrong dtype, wrong shape convention) the batch is wasted *and*
the failure looks like a data problem.  bc3/bc3c only prove the checker can say
FAIL; nothing yet proved it can say PASS.

So this builds a synthetic corpus whose columns are exactly the shape the v4
writers emit (`label_*`/`mask_*`, the label inside its mask on supervised rows,
-1 elsewhere, a real `episode_outcome`, `obs_version` as a one-element array,
`entity_flags` carrying the alive + `discovered` bits) and asserts four things:

  pass A -- real thresholds: the only failures are `rows` and `target_cell`,
            which a 5-row corpus cannot by construction satisfy.
  pass B -- thresholds lowered to what 5 rows can meet: fail=0, i.e. every gate
            is reachable green, so a real batch cannot be blocked by a shape
            mis-read.
  pass C -- a genuinely undiscovered enemy row is caught as `leaked`, and a
            zero-filled merge artifact is counted as `flags_absent` instead.
  pass D -- breaking the contract invariant (a `group == SLOT` press that names
            no unit) is caught by `slot_matches_group`.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import tempfile
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode, GroupMode  # noqa: E402
from env.native_commander_adapter import OBJECT_DISCOVERED  # noqa: E402

ALIVE = 1
MAX_SLOTS = 4096
ITEM_COLS = 1024
N = 5
HEAD_COLS = {"mode": 11, "group": 4, "queue": 4, "repeat": 4,
             "item_id": ITEM_COLS, "unit_slot": MAX_SLOTS,
             "target_slot": MAX_SLOTS, "target_cell": MAX_SLOTS}
NO = -1


def _mask(name: str, legal: list[list[int]]) -> np.ndarray:
    m = np.zeros((N, HEAD_COLS[name]), dtype=np.int8)
    for row, cols in enumerate(legal):
        for c in cols:
            m[row, c] = 1
    return m


def _build(path: Path, leak_last_enemy: bool = False,
           break_slot_group: bool = False) -> None:
    # rows: NOOP / PRODUCE / ATTACK / BUILD / SCOUT -- the SCOUT row is the only
    # one that names a single unit (group == SLOT), which is what the contract
    # says `unit_slot` supervision is allowed to exist on.
    label = {
        "mode": np.array([int(CommandMode.NOOP), int(CommandMode.PRODUCE),
                          int(CommandMode.ATTACK), int(CommandMode.BUILD),
                          int(CommandMode.SCOUT)], dtype=np.int64),
        "group": np.array([int(GroupMode.ALL)] * 4
                          + [int(GroupMode.SLOT)], dtype=np.int64),
        "unit_slot": np.array([NO, NO, NO, NO, 4], dtype=np.int64),
        "target_slot": np.array([NO, NO, 7, NO, 2], dtype=np.int64),
        "target_cell": np.array([NO, NO, 5, NO, 9], dtype=np.int64),
        "item_id": np.array([NO, 11, NO, 22, NO], dtype=np.int64),
        "queue": np.array([0, 1, 0, 1, 0], dtype=np.int64),
        "repeat": np.array([2, 2, 1, 3, 2], dtype=np.int64),
    }
    if break_slot_group:
        label["group"][0] = int(GroupMode.SLOT)      # names no unit: drift
    mask = {
        "mode": _mask("mode", [[0, 1, 6, 7], [0, 6], [0, 2, 6], [0, 7],
                               [0, 4]]),
        "group": _mask("group", [[0, 1, 2, 3]] * N),
        "unit_slot": _mask("unit_slot", [[1, 2], [3], [4, 5], [6], [4, 7]]),
        "target_slot": _mask("target_slot", [[0], [0], [6, 7], [0], [2, 3]]),
        "target_cell": _mask("target_cell", [[0, 1], [0, 2], [5, 6], [0],
                                             [8, 9, 10]]),
        "item_id": _mask("item_id", [[0, 5], [10, 11], [0], [20, 22], [0]]),
        "queue": _mask("queue", [[0, 1], [0, 1], [0], [1], [0, 1]]),
        "repeat": _mask("repeat", [[1, 2, 3], [2], [0, 1], [3], [2]]),
    }
    entities = np.zeros((N, 8, 10), dtype=np.float32)
    entity_mask = np.ones((N, 8), dtype=bool)
    flags = np.full((N, 8), ALIVE | OBJECT_DISCOVERED, dtype=np.int32)
    entities[:, :, 1] = 1.0            # default: own
    entities[:, 3:, 1] = 0.0           # columns 3..7 are enemy objects
    flags[:, 3] = 0                    # zero-filled by an old-shard merge
    if leak_last_enemy:
        flags[:, 7] = ALIVE            # visible enemy that was never discovered
    payload: dict[str, np.ndarray] = {
        "entities": entities,
        "entity_mask": entity_mask,
        "entity_flags": flags,
        "global_": np.zeros((N, 16), dtype=np.float32),
        "grid": np.zeros((N, 4, 8, 8), dtype=np.float32),
        "frame": np.arange(1, N + 1, dtype=np.int64) * 10,
        "reason": np.array(["dagger:hold-sampled"] * N),
        "episode_outcome": np.array(["loss", "loss", "win", "win", "loss"]),
        "obs_version": np.asarray([4], dtype=np.int64),
    }
    for name, value in label.items():
        payload["label_" + name] = value
    for name, value in mask.items():
        payload["mask_" + name] = value
    np.savez_compressed(path, **payload)


def _run(gates, npz: Path) -> tuple[int, str]:
    buf = io.StringIO()
    sys.argv = [sys.argv[0], "--npz", str(npz)]
    with contextlib.redirect_stdout(buf):
        rc = gates.main()
    return rc, buf.getvalue()


def _failed(out: str) -> list[str]:
    return sorted(line.split()[1] for line in out.splitlines()
                  if line.startswith("GATE ") and " FAIL " in line)


def main() -> int:
    spec = importlib.util.spec_from_file_location(
        "corpus_gates", str(AI / "runs" / "_check_corpus_gates.py"))
    if spec is None or spec.loader is None:
        print("TEST_GATES_FAIL cannot load _check_corpus_gates.py")
        return 1
    gates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gates)

    failures: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        good = tmp / "good.npz"
        _build(good)

        # pass A: real thresholds.  Only the two size gates may fail.
        rc, out = _run(gates, good)
        failed = _failed(out)
        if failed != ["rows", "target_cell"]:
            failures.append("passA_failed=%s" % failed)
        if rc != 1:
            failures.append("passA_rc=%d" % rc)
        print("TEST_GATES_A fail_gates=%s rc=%d" % (failed, rc))
        for line in out.splitlines():
            if line.startswith("GATE_INFO head") or "slot_matches" in line:
                print("  " + line)

        # pass B: lower what 5 rows cannot reach; everything must go green.
        gates.MIN_ROWS = 1
        gates.MIN_CELL_LABELLED = 1
        rc, out = _run(gates, good)
        failed = _failed(out)
        if failed or rc != 0:
            failures.append("passB_failed=%s rc=%d" % (failed, rc))
        if "leaked=0" not in out:
            failures.append("passB_no_clean_fairness")
        if "flags_absent=5" not in out:
            failures.append("passB_absent_count_wrong")
        print("TEST_GATES_B fail_gates=%s rc=%d" % (failed, rc))

        # pass C: a real leak is not absorbed by the absent-row count.
        leaky = tmp / "leaky.npz"
        _build(leaky, leak_last_enemy=True)
        rc, out = _run(gates, leaky)
        if rc != 1 or "leaked=5" not in out:
            failures.append("passC_leak_not_caught rc=%d" % rc)
        print("TEST_GATES_C rc=%d" % rc)

        # pass D: contract drift -- a SLOT press that names no unit.
        drifted = tmp / "drift.npz"
        _build(drifted, break_slot_group=True)
        rc, out = _run(gates, drifted)
        if rc != 1 or "slot_matches_group" not in _failed(out):
            failures.append("passD_drift_not_caught rc=%d failed=%s"
                            % (rc, _failed(out)))
        print("TEST_GATES_D fail_gates=%s" % (_failed(out)))

    for line in failures:
        print("TEST_GATES_DEFECT %s" % line)
    if failures:
        print("TEST_GATES_FAIL n=%d" % len(failures))
        return 1
    print("TEST_GATES_OK n=4 (green reachable, real thresholds honest, "
          "leak caught, slot/group drift caught)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
