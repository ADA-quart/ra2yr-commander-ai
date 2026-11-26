"""Pre-registered corpus gates for a freshly collected teacher corpus.

Every threshold here was written down *before* the batch it judges, from the two
failures these gates exist to catch:

  * ``commander_bc3.npz`` had **0** NOOP labels while NOOP was legal in all 4090
    rows -- the collector's dead-button filter was eating them (#100), and a
    policy trained on it cannot learn to wait.
  * the same file's ``label_target_cell`` held 145 rows all equal to one value
    (7231) -- a head with ``distinct == 1`` has no supervision at all, so
    "that head's top1 is 0" was a recording gap masquerading as an imitation
    ceiling.

So every head is reported as ``labelled / distinct / mean-legal-columns``, where
``labelled`` counts rows whose **label is inside its own mask** -- that is the
row that gets a gradient, because ``masked_ce`` ANDs the validity with
``masks.gather(label)`` (train_commander_bc_v2.py:171-176), so a label the mask
rejects is unsupervised no matter what value was recorded.  ``distinct`` counts
the values seen on those supervised rows only (a filler zero on unsupervised rows
is not a class), and mean-legal-columns says how big the choice the model is
being asked to make actually is.  GATE lines can fail a corpus; GATE_INFO lines
exist so the next attribution does not have to re-measure them.
"""
from __future__ import annotations

import argparse
import collections
import subprocess
import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode, GroupMode  # noqa: E402
from env.train_commander_bc_v2 import coarse_cell, coarse_mask  # noqa: E402

FINE_CELLS = 512 * 512

HEADS = ("mode", "group", "unit_slot", "target_slot", "target_cell",
         "item_id", "queue", "repeat")
MODE_NAMES = {int(m): m.name for m in CommandMode}
GROUP_NAMES = {int(g): g.name for g in GroupMode}
EXPECTED_OBS_VERSION = 4

# Carried over from _collect_bc3.sh (#90-95); the last three are the structural
# holes this round fixed on the recording side and now verify on the data side.
MIN_ROWS = 6000
MAX_HARVEST = 8
MIN_BUILD_SHARE = 5.0
MIN_PRODUCE_SHARE = 5.0
MIN_CELL_LABELLED = 500


def _supervision(label: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-row: is the recorded label a legal column of its own mask?

    No dtype cast on the mask: `mask_target_cell` is [rows, 512*512] and copying it
    to bool costs another gigabyte for no information.
    """
    m = np.asarray(mask)
    lab = np.asarray(label).astype(np.int64).reshape(-1)
    if m.ndim != 2 or m.shape[1] == 0 or len(lab) != m.shape[0]:
        return np.zeros(len(lab), dtype=bool)
    inside = (lab >= 0) & (lab < m.shape[1])
    picked = m[np.arange(len(lab)), lab.clip(0, m.shape[1] - 1)] > 0
    return np.asarray(picked, dtype=bool) & inside


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--fair-check",
                    default=str(AI / "runs" / "_fair_check_corpus.py"))
    args = ap.parse_args()

    arr: dict[str, np.ndarray] = {}
    with np.load(args.npz, allow_pickle=False) as d:
        wanted = ["obs_version", "episode_outcome", "frame", "reason"]
        for name in HEADS:
            wanted.append("label_" + name)
            wanted.append("mask_" + name)
        for key in wanted:
            if key in d.files:
                arr[key] = np.asarray(d[key])

    fails = 0

    def gate(name: str, ok: bool, detail: str) -> None:
        nonlocal fails
        fails += 0 if ok else 1
        print("GATE %-18s %s %s" % (name, "PASS" if ok else "FAIL", detail))

    def info(name: str, detail: str) -> None:
        print("GATE_INFO %-14s %s" % (name, detail))

    rows = int(len(arr["label_mode"])) if "label_mode" in arr else 0
    gate("rows", rows >= MIN_ROWS, "rows=%d min=%d" % (rows, MIN_ROWS))

    # The cell head is the one head whose mask the training loader re-shapes: the
    # file stores a FINE [rows, 512*512] mask and a FINE label, and the loader
    # coarse-ifies both (`coarse_cell`/`coarse_mask`, train_commander_bc_v2.py
    # :104-117) before gathering.  Counting supervision on the fine mask would
    # therefore *understate* it -- a target standing on an impassable fine pixel
    # still gets a gradient if its 8x8 block is legal.  Report both, gate on the
    # one that matches what the model is trained on.
    cell_info: dict[str, object] | None = None
    if "label_target_cell" in arr and "mask_target_cell" in arr:
        cm_raw = np.asarray(arr["mask_target_cell"])
        cl = np.asarray(arr["label_target_cell"]).astype(np.int64)
        fine_sup = _supervision(cl, cm_raw)
        fine_cols = float(cm_raw.sum(axis=1).mean()) if cm_raw.ndim == 2 else 0.0
        if cm_raw.ndim == 2 and cm_raw.shape[1] == FINE_CELLS:
            coarse = coarse_mask(cm_raw)
            coarse_lab = coarse_cell(cl)
            loaded_sup = _supervision(coarse_lab, coarse)
            coarse_cols = float(coarse.sum(axis=1).mean())
            del coarse
        else:                                    # already-coarse corpus
            coarse_lab = cl
            loaded_sup = fine_sup
            coarse_cols = fine_cols
        del arr["mask_target_cell"]
        cell_info = {"fine_sup": fine_sup, "loaded_sup": loaded_sup,
                     "coarse_label": coarse_lab, "fine_cols": fine_cols,
                     "coarse_cols": coarse_cols}

    for name in HEADS:
        label = arr.get("label_" + name)
        mask = arr.get("mask_" + name)
        if name == "target_cell":
            if cell_info is None:
                info("head", "head=%-11s absent=mask" % name)
                continue
            sup = np.asarray(cell_info["loaded_sup"])
            lab = np.asarray(cell_info["coarse_label"])
            info("head", "head=%-11s labelled=%5d (%.1f%%) distinct=%5d "
                         "mean_legal_cols=%6.1f [coarse as loaded; fine-exact "
                         "labelled=%d, fine cols=%.1f]"
                 % (name, int(sup.sum()), 100.0 * sup.sum() / max(1, rows),
                    int(len(np.unique(lab[sup]))) if sup.any() else 0,
                    float(cell_info["coarse_cols"]),
                    int(np.asarray(cell_info["fine_sup"]).sum()),
                    float(cell_info["fine_cols"])))
            continue
        if label is None or mask is None:
            info("head", "head=%-11s absent=%s"
                 % (name, "label" if label is None else "mask"))
            continue
        m = np.asarray(mask, dtype=bool)
        cols = m.sum(axis=1).astype(np.float64)
        sup = _supervision(label, m)
        legal = int(np.count_nonzero(cols > 0))
        info("head", "head=%-11s labelled=%5d (%.1f%%) distinct=%5d "
                     "mean_legal_cols=%6.1f"
             % (name, int(sup.sum()), 100.0 * sup.sum() / max(1, rows),
                int(len(np.unique(np.asarray(label)[sup]))) if sup.any() else 0,
                float(cols[cols > 0].mean()) if legal else 0.0))

    obs = arr.get("obs_version")
    if obs is None:
        gate("obs_version", False, "column absent")
    else:
        o = np.asarray(obs).reshape(-1)
        gate("obs_version", bool((o == EXPECTED_OBS_VERSION).all()),
             "min=%d max=%d expect=%d" % (int(o.min()), int(o.max()),
                                          EXPECTED_OBS_VERSION))

    mode = arr.get("label_mode")
    mask_mode = arr.get("mask_mode")
    if mode is None or mask_mode is None:
        gate("noop_labels", False, "mode columns absent")
        gate("build_share", False, "mode columns absent")
        gate("produce_share", False, "mode columns absent")
        gate("harvest_labels", False, "mode columns absent")
    else:
        mm = np.asarray(mask_mode, dtype=bool)
        sup_mode = _supervision(mode, mm)
        noop_legal = mm[:, int(CommandMode.NOOP)]
        counts = collections.Counter(int(v) for v in mode)
        noop_sup = int(np.count_nonzero(
            sup_mode & (np.asarray(mode).astype(np.int64)
                        == int(CommandMode.NOOP))))
        gate("noop_labels", noop_sup > 0,
             "supervised=%d of %d NOOP-legal rows (bc3 was 0 of 4090)"
             % (noop_sup, int(noop_legal.sum())))
        for value, count in sorted(counts.items()):
            sup_count = int(np.count_nonzero(
                sup_mode & (np.asarray(mode).astype(np.int64) == value)))
            info("mode", "%-9s %5d %5.1f%% (supervised %5d)"
                 % (MODE_NAMES.get(value, value), count,
                    100.0 * count / max(1, rows), sup_count))
        build = counts.get(int(CommandMode.BUILD), 0)
        produce = counts.get(int(CommandMode.PRODUCE), 0)
        harvest = counts.get(int(CommandMode.HARVEST), 0)
        gate("build_share", 100.0 * build / max(1, rows) > MIN_BUILD_SHARE,
             "BUILD=%d share=%.2f%% min=%.1f%%"
             % (build, 100.0 * build / max(1, rows), MIN_BUILD_SHARE))
        gate("produce_share",
             100.0 * produce / max(1, rows) >= MIN_PRODUCE_SHARE,
             "PRODUCE=%d share=%.2f%% min=%.1f%%"
             % (produce, 100.0 * produce / max(1, rows), MIN_PRODUCE_SHARE))
        gate("harvest_labels", harvest <= MAX_HARVEST,
             "HARVEST=%d max=%d" % (harvest, MAX_HARVEST))

    outcome = arr.get("episode_outcome")
    if outcome is None:
        gate("episode_outcome", False, "column absent (bc3 had none)")
    else:
        c = collections.Counter(str(v) for v in outcome)
        unknown = c.get("unknown", 0)
        gate("episode_outcome", rows > 0 and unknown == 0,
             "unknown=%d of %d; %s"
             % (unknown, rows, sorted(c.items(), key=lambda kv: -kv[1])))

    if cell_info is None:
        gate("target_cell", False, "cell columns absent")
    else:
        # Same predicate as the GATE_INFO line above: supervise the head on the
        # mask the loader actually gathers against (coarse), and count distinct
        # values on the coarse label.  bc3 reads supervised=145 distinct=1 here --
        # one repeated block, i.e. no supervision at all.
        sup_cell = np.asarray(cell_info["loaded_sup"])
        labelled = int(sup_cell.sum())
        lab_cell = np.asarray(cell_info["coarse_label"])
        distinct = int(len(np.unique(lab_cell[sup_cell]))) if labelled else 0
        fine_labelled = int(np.asarray(cell_info["fine_sup"]).sum())
        gate("target_cell", labelled >= MIN_CELL_LABELLED and distinct > 1,
             "supervised=%d distinct=%d fine-exact=%d "
             "(bc3 was supervised=145 distinct=1)"
             % (labelled, distinct, fine_labelled))

    slot = arr.get("label_unit_slot")
    slot_mask = arr.get("mask_unit_slot")
    group = arr.get("label_group")
    if slot is None or slot_mask is None or group is None:
        gate("slot_matches_group", False, "slot/group columns absent")
    else:
        # The contract's own invariant: a unit slot is only named when the press
        # selects a one-unit group, so `unit_slot` is supervised exactly on the
        # `group == SLOT` rows.  bc3 satisfies it with zero disagreement
        # (146 == 146).  A corpus that breaks it means the recorder or the
        # teacher changed what `unit_slot` *means*, and no head-top1 number
        # would explain that -- it must be read as a semantics drift, not as a
        # model failure.
        sup_slot = _supervision(slot, slot_mask)
        is_slot = np.asarray(group).astype(np.int64) == int(GroupMode.SLOT)
        slot_only = int(np.count_nonzero(sup_slot & ~is_slot))
        group_only = int(np.count_nonzero(is_slot & ~sup_slot))
        gate("slot_matches_group", slot_only == 0 and group_only == 0,
             "supervised=%d group_SLOT=%d slot_only=%d group_only=%d"
             % (int(sup_slot.sum()), int(is_slot.sum()), slot_only, group_only))
        if mode is not None:
            mv = np.asarray(mode).astype(np.int64)
            gv = np.asarray(group).astype(np.int64)
            for value in sorted(set(mv.tolist())):
                hist = collections.Counter(int(g) for g in gv[mv == value])
                info("group_of_mode", "%-9s %s"
                     % (MODE_NAMES.get(value, value),
                        {GROUP_NAMES.get(k, k): v for k, v in hist.items()}))

    frame = arr.get("frame")
    if frame is not None:
        info("frame", "max=%d" % int(np.asarray(frame).max()))
    reason = arr.get("reason")
    if reason is not None:
        rc = collections.Counter(str(v).split(":")[0] for v in reason)
        info("reason", str(sorted(rc.items(), key=lambda kv: -kv[1])[:5]))

    proc = subprocess.run([sys.executable, args.fair_check, "--npz", args.npz],
                          capture_output=True, text=True)
    leaked = None
    for text in (proc.stdout or "").strip().splitlines():
        print(text)
        if "leaked=" in text:
            leaked = int(text.split("leaked=")[1].split()[0])
    if leaked is None:
        gate("fairness", False, "no FAIR_CHECK line: %s"
             % ((proc.stdout or "") + (proc.stderr or "")))
    else:
        gate("fairness", leaked == 0, "leaked=%d" % leaked)

    print("CORPUS_GATES npz=%s fail=%d" % (args.npz, fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
