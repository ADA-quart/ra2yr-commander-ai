"""Task #96 (plan Task 4b): give bc3's ATTACK labels their fine target cell.

Offline only -- no engine, no new data, read-only on the source corpus.  It
writes `runs/commander_bc3c.npz`: a copy of `runs/commander_bc3.npz` whose
`label_target_cell` column additionally carries, for every ATTACK row that has
a `label_target_slot`, the *fine* cell (`y * 512 + x`) of the targeted object.

Why the cell is recoverable from data already in the file
---------------------------------------------------------
`env/commander_observation.py:131-133` puts the map extent into the global
vector (`global_[6] = map_w / 512.0`, `global_[7] = map_h / 512.0`), and
`env/commander_observation.py:71-83` stores each object's lepton coordinate
normalised by that same extent (`row[3] / (map_w * 256.0)`,
`row[4] / (map_h * 256.0)`).  `entities[i]` is written from `objects[i]` with
the index preserved, so `entities[row, label_target_slot]` *is* the targeted
object's row.  Per row:

    map_w = round(global_[row, 6] * 512.0)
    map_h = round(global_[row, 7] * 512.0)
    x     = int(entities[row, slot, 2] * map_w * 256.0) // 256
    y     = int(entities[row, slot, 3] * map_h * 256.0) // 256

The `int(...)`-then-`// 256` integer semantics are `native_commander_adapter
._object_cell:483-486` verbatim; nothing is rounded.

Rules that shape this (controller rulings R13/R15)
--------------------------------------------------
* The cell is a FINE index (`y * 512 + x`), never a coarse one:
  `env/train_commander_bc_v2.py:105-116` coarse-ifies `label_target_cell` on
  load, so writing a coarse index would be divided by 8 twice.
* A cell is written only when the row's own `mask_target_cell` (the fine-grid
  mask, `(N, 512*512)`, index `y * 512 + x`) allows it -- the same guard the
  recorder applies to new recordings (`label_with_target_cell`, Task 2).
  `masked_ce:171-176` already does `valid &= masks.gather(...)`, so an illegal
  label would contribute no gradient anyway; leaving it in the file would only
  make the coverage count and the scored count disagree.  This is a coverage
  discount, not a corruption fix.
* An existing `label_target_cell >= 0` is never overwritten (the 145 constant
  SCOUT labels stay exactly as they are).
* `allow_pickle=False` everywhere.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

SRC = AI / "runs/commander_bc3.npz"
DST = AI / "runs/commander_bc3c.npz"
FINE = 512                       # fine grid side; mask length is FINE*FINE
CELL_LEPTONS = 256               # RA2 cell size in leptons
COARSE = 8                       # train_commander_bc_v2 coarse block, in cells
ATTACK = 2                       # CommandMode.ATTACK
REQUIRED = ("entities", "global_", "label_target_slot", "label_target_cell",
            "mask_target_cell", "obs_version")


def blocked(msg: str) -> None:
    print("RETROFIT-BLOCKED: " + msg, flush=True)
    raise SystemExit(1)


def main() -> None:
    d = np.load(SRC, allow_pickle=False)
    missing = [k for k in REQUIRED if k not in d.files]
    if missing:
        blocked("source is missing keys %s" % (missing,))

    n = int(d["entities"].shape[0])
    ent = d["entities"]
    glob = d["global_"]
    slot = d["label_target_slot"].astype(np.int64)
    old_cell = d["label_target_cell"].astype(np.int64)
    modes = d["label_mode"].astype(np.int64)
    if ent.ndim != 3 or ent.shape[2] != 10 or ent.dtype != np.float32:
        blocked("entities shape/dtype %s %s != (N, table, 10) float32"
                % (ent.shape, ent.dtype))
    if glob.shape != (n, 16) or glob.dtype != np.float32:
        blocked("global_ shape/dtype %s %s" % (glob.shape, glob.dtype))
    if d["mask_target_cell"].shape != (n, FINE * FINE):
        blocked("mask_target_cell shape %s != (%d, %d)"
                % (d["mask_target_cell"].shape, n, FINE * FINE))
    if old_cell.shape != (n,) or slot.shape != (n,):
        blocked("label length mismatch")

    # ---- map extent, straight out of the observation vector ---------------
    w = np.rint(glob[:, 6].astype(np.float64) * 512.0).astype(np.int64)
    h = np.rint(glob[:, 7].astype(np.float64) * 512.0).astype(np.int64)
    extent_err = np.maximum(np.abs(glob[:, 6].astype(np.float64) * 512.0 - w),
                            np.abs(glob[:, 7].astype(np.float64) * 512.0 - h))
    print("RETROFIT rows=%d extent_w=%s extent_h=%s max_quantise_err=%.3e"
          % (n, sorted(Counter(w.tolist()).items()),
             sorted(Counter(h.tolist()).items()), float(extent_err.max())),
          flush=True)
    if int((w <= 0).sum()) or int((h <= 0).sum()):
        blocked("non-positive derived map extent")
    if int((w > FINE).sum()) or int((h > FINE).sum()):
        blocked("derived map extent outside the 512x512 contract map")

    # ---- candidate rows: ATTACK labels with a slot but no cell ------------
    cand = np.nonzero((slot >= 0) & (old_cell < 0))[0]
    print("RETROFIT candidates=%d pre_existing_cells=%d"
          % (cand.size, int((old_cell >= 0).sum())), flush=True)
    if int((slot[cand] >= ent.shape[1]).sum()):
        blocked("label_target_slot outside the stored entity table (%d)"
                % ent.shape[1])
    print("RETROFIT candidate_modes=%s (ATTACK=%d) max_slot=%d table=%d"
          % (sorted(Counter(modes[cand].tolist()).items()), ATTACK,
             int(slot[cand].max()), ent.shape[1]), flush=True)
    if int((modes[cand] != ATTACK).sum()):
        blocked("non-ATTACK rows carry a target slot; spec says ATTACK only")
    vis = d["entity_mask"][cand, slot[cand]]
    if int((~vis).sum()):
        blocked("%d candidate slots are not live entity rows"
                % int((~vis).sum()))

    # Advanced indexing with two equal-length index arrays plus a scalar
    # column index gathers element-wise, so the (4090, 512, 10) table is never
    # copied per candidate.
    idx = np.arange(cand.size)
    slot_c = slot[cand]
    x_lep = ent[cand, slot_c, 2].astype(np.float64) * (w[cand] * CELL_LEPTONS)
    y_lep = ent[cand, slot_c, 3].astype(np.float64) * (h[cand] * CELL_LEPTONS)
    # _object_cell semantics: int(raw) // 256  (truncation, never rounding).
    fx = x_lep.astype(np.int64) // CELL_LEPTONS
    fy = y_lep.astype(np.int64) // CELL_LEPTONS
    oob = int(((fx < 0) | (fx >= w[cand]) | (fy < 0) | (fy >= h[cand])).sum())
    print("RETROFIT derived_cells=%d outside_own_extent=%d"
          % (cand.size, oob), flush=True)
    if oob:
        blocked("derived cell outside the row's own map extent")
    fine = fy * FINE + fx

    # ---- fine-mask guard (gather only the candidate rows' slices) ---------
    mk = d["mask_target_cell"]
    legal = np.zeros(cand.size, dtype=bool)
    step = 256
    for start in range(0, cand.size, step):
        r = cand[start:start + step]
        c = fine[start:start + step]
        legal[start:start + step] = np.asarray(mk[r, c], dtype=np.int8) > 0
        del r, c
    kind = np.rint(ent[cand, slot_c, 6].astype(np.float64)
                   * 5.0).astype(np.int64)
    KNAMES = {0: "ANY", 1: "BUILDING", 2: "INFANTRY", 3: "VEHICLE",
              4: "AIRCRAFT"}
    print("RETROFIT fine_legality=%.4f legal=%d of %d"
          % (float(legal.mean()), int(legal.sum()), cand.size), flush=True)
    for k in sorted(set(kind.tolist())):
        m = kind == k
        print("RETROFIT kind=%s(%s) n=%d fine=%.3f"
              % (KNAMES.get(int(k), k), k, int(m.sum()),
                 float(legal[m].mean())), flush=True)
    # coarse (any-cell-in-block) view, for the error-budget / coverage report
    # only -- the reduction matches train_commander_bc_v2.coarse_mask:75-79.
    coarse_idx = (fy // COARSE) * 64 + (fx // COARSE)
    cm = (mk[cand].reshape(cand.size, FINE, FINE)
          .reshape(cand.size, 64, COARSE, 64, COARSE).any(axis=(2, 4))
          .reshape(cand.size, 4096).astype(bool))
    cl = cm[idx, coarse_idx]
    print("RETROFIT coarse_mask_legality=%.4f legal=%d  (reference only)"
          % (float(cl.mean()), int(cl.sum())), flush=True)
    for k in sorted(set(kind.tolist())):
        m = kind == k
        print("RETROFIT kind=%s(%s) coarse=%.3f"
              % (KNAMES.get(int(k), k), k, float(cl[m].mean())), flush=True)
    del cm

    # ---- error budget: floor vs round on the reconstructed leptons --------
    rx = np.rint(x_lep).astype(np.int64) // CELL_LEPTONS
    ry = np.rint(y_lep).astype(np.int64) // CELL_LEPTONS
    diff_fine = int(((rx != fx) | (ry != fy)).sum())
    diff_coarse = int((((rx // COARSE) != (fx // COARSE))
                       | ((ry // COARSE) != (fy // COARSE))).sum())
    tol = np.finfo(np.float32).eps * np.maximum(np.abs(x_lep), np.abs(y_lep))
    edge_x = np.minimum(x_lep % CELL_LEPTONS,
                        CELL_LEPTONS - x_lep % CELL_LEPTONS)
    edge_y = np.minimum(y_lep % CELL_LEPTONS,
                        CELL_LEPTONS - y_lep % CELL_LEPTONS)
    near_edge = int((np.minimum(edge_x, edge_y) < 1e-3).sum())
    near_tol = int((np.minimum(edge_x, edge_y) < tol).sum())
    print("RETROFIT budget floor_vs_round_fine=%d coarse=%d "
          "within_1e-3_lepton_of_cell_edge=%d within_float32_tol=%d"
          % (diff_fine, diff_coarse, near_edge, near_tol), flush=True)

    # ---- self-consistency round trip -------------------------------------
    ex = ent[cand, slot_c, 2].astype(np.float64)
    ey = ent[cand, slot_c, 3].astype(np.float64)
    inside = ((fx.astype(np.float64) <= ex * w[cand])
              & (ex * w[cand] < fx + 1.0)
              & (fy.astype(np.float64) <= ey * h[cand])
              & (ey * h[cand] < fy + 1.0))
    back_x = (fx + 0.5) / w[cand]
    back_y = (fy + 0.5) / h[cand]
    resid = np.maximum(np.abs(back_x - ex), np.abs(back_y - ey))
    # half a cell in normalised units is the exact reconstruction tolerance;
    # anything above it plus one float32 ulp would be a real inconsistency.
    slack = 0.5 / w[cand] + np.finfo(np.float32).eps
    rt_bad = int((resid > slack).sum())
    print("RETROFIT roundtrip in_cell=%d/%d outside_float32_eps=%d "
          "max_resid_beyond_half_cell=%.3e"
          % (int(inside.sum()), cand.size, rt_bad,
             float(np.maximum(resid - 0.5 / w[cand], 0).max())), flush=True)

    # ---- write the new column and the new file ---------------------------
    new_cell = old_cell.copy()
    write_sel = cand[legal]
    new_cell[write_sel] = fine[legal]
    written = int((new_cell != old_cell).sum())
    print("RETROFIT written=%d kept_illegal=%d"
          % (written, int((~legal).sum())), flush=True)
    if written < 1:
        blocked("nothing to write")

    payload = {}
    for k in d.files:
        payload[k] = new_cell if k == "label_target_cell" else np.asarray(d[k])
    np.savez_compressed(DST, **payload)
    del payload
    size_mb = DST.stat().st_size / 2 ** 20
    print("RETROFIT wrote=%s size_mb=%.2f" % (DST, size_mb), flush=True)

    # ---- acceptance checks -----------------------------------------------
    import hashlib
    from env.train_commander_bc_v2 import coarse_cell

    md5 = hashlib.md5(SRC.read_bytes()).hexdigest()
    print("RETROFIT bc3_md5=%s" % md5, flush=True)

    s = np.load(SRC, allow_pickle=False)
    t = np.load(DST, allow_pickle=False)
    if sorted(s.files) != sorted(t.files):
        blocked("key set changed: %s vs %s" % (s.files, t.files))
    changed = []
    for k in s.files:
        a, b = np.asarray(s[k]), np.asarray(t[k])
        if a.shape != b.shape or a.dtype != b.dtype:
            blocked("key %s shape/dtype changed %s%s -> %s%s"
                    % (k, a.shape, a.dtype, b.shape, b.dtype))
        if k == "label_target_cell":
            changed.append(int(np.count_nonzero(a != b)))
        elif a.dtype.kind == "f":
            if not (np.array_equal(a, b, equal_nan=True)
                    and int(np.count_nonzero(np.isnan(a)))
                    == int(np.count_nonzero(np.isnan(b)))):
                blocked("key %s float values changed" % k)
        elif not np.array_equal(a, b):
            blocked("key %s values changed" % k)
    print("CHECK4 other_keys_identical=%d label_target_cell_diff=%d written=%d"
          % (len(s.files) - 1, changed[0], written), flush=True)
    if changed[0] != written:
        blocked("diff count %d != written %d" % (changed[0], written))
    if not np.array_equal(t["obs_version"], s["obs_version"]):
        blocked("obs_version changed")

    lab = t["label_target_cell"]
    cc = coarse_cell(lab)
    distinct_all = int(np.unique(cc[lab >= 0]).size)
    print("CHECK1 written=%d (bar >=1880)" % written, flush=True)
    print("CHECK2 distinct_coarse_after_load=%d labelled=%d (bar distinct>=50)"
          % (distinct_all, int((lab >= 0).sum())), flush=True)
    print("CHECK3 roundtrip_in_cell=%d/%d outside_float32_eps=%d "
          "budget_fine_diff=%d budget_coarse_diff=%d"
          % (int(inside.sum()), cand.size, rt_bad, diff_fine, diff_coarse),
          flush=True)

    # the loader's own view (post coarse-ification) is what training sees
    from env.train_commander_bc_v2 import CommanderBCDatasetV2
    ds = CommanderBCDatasetV2(DST)
    dl = ds.labels["target_cell"]
    ds_distinct = int(np.unique(dl[dl >= 0]).size)
    obs_v = int(np.asarray(t["obs_version"]).reshape(-1)[0])
    print("CHECK6 dataset loaded rows=%d obs_version=%s labelled=%d "
          "distinct=%d slot_labelled=%d"
          % (len(ds), obs_v, int((dl >= 0).sum()), ds_distinct,
             int((ds.labels["target_slot"] >= 0).sum())), flush=True)
    dm = ds.masks["target_cell"]
    safe_dl = np.clip(dl, 0, dm.shape[1] - 1)
    scored = int(((dl >= 0) & dm[np.arange(len(dl)), safe_dl]).sum())
    print("CHECK6 dataset_scored_in_coarse_mask=%d of labelled=%d"
          % (scored, int((dl >= 0).sum())), flush=True)
    if obs_v != 3:
        blocked("obs_version is %s, expected 3" % obs_v)

    print("RETROFIT_DONE written=%d distinct_coarse=%d labelled=%d"
          % (written, ds_distinct, int((dl >= 0).sum())), flush=True)


if __name__ == "__main__":
    main()
