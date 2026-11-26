"""Split a commander corpus into episode-grouped train/val and named pools.

A row-wise random split is worthless here: the harness records one label per
~8 decisions inside a deterministic opening, so a val row almost always has a
train row eight decisions earlier describing the same state, and the "held-out"
TOP1 would measure memorisation.  The split is therefore by *episode*, recovered
from the `frame` column (frames increase within an episode and reset at the next
one), and every pool is drawn from the train side only.

Pools are also how the two axes stay controlled: `NAME:c1,c2,c3:1200` takes 400
rows from each condition, so a diversity comparison at matched sample count is
one argument, not one script.

Usage:
  python runs/_abl_slice.py --in old=runs/commander_bc2.npz \
      --pool v500:old:500 --pool vfull:old:0 --out-dir runs/abl
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]


def episode_groups(frames: np.ndarray) -> np.ndarray:
    # A reset is a *decrease*: the recorder's incremental 200-decision flush can
    # repeat the last frame, and treating equality as a boundary cut those
    # episodes in half and left one-row groups in the "val" set.
    new = np.ones(len(frames), dtype=bool)
    new[1:] = frames[1:] < frames[:-1]
    return np.cumsum(new) - 1


def row_keys(d) -> tuple[list[str], list[str], int]:
    n = len(d["frame"])
    keys = [k for k in d.files if d[k].ndim >= 1 and d[k].shape[0] == n]
    return keys, [k for k in d.files if k not in keys], n


def write_subset(members: list[tuple[str, np.ndarray]], out: Path) -> None:
    """members = [(npz path, row indices, provenance tag), ...]"""
    payload: dict[str, np.ndarray] = {}
    first = np.load(members[0][0], allow_pickle=False)
    keys, meta, _ = row_keys(first)
    for k in meta:
        payload[k] = first[k]
    del first
    for k in keys:
        payload[k] = np.concatenate([np.load(p, allow_pickle=False)[k][rows]
                                     for p, rows, _ in members])
    payload["src"] = np.concatenate(
        [np.full(len(rows), tag, dtype="<U32") for _, rows, tag in members])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    del payload


def mode_hist(path: Path) -> dict:
    lab = np.load(path, allow_pickle=False)["label_mode"]
    return dict(collections.Counter(lab[lab >= 0].tolist()).most_common(6))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="sources", action="append", required=True,
                    help="NAME=path.npz (repeatable)")
    ap.add_argument("--pool", action="append", default=[],
                    help="NAME:SRC[,SRC...]:N  (N=0 keeps every train row; "
                         "with several sources N is split evenly)")
    ap.add_argument("--out-dir", default=str(AI / "runs" / "abl"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    srcs: dict[str, str] = {}
    for item in args.sources:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit("--in must be NAME=path: " + item)
        srcs[name] = path if Path(path).is_absolute() else str(AI / path)

    train_rows: dict[str, np.ndarray] = {}
    for name, path in srcs.items():
        d = np.load(path, allow_pickle=False)
        n = len(d["frame"])
        gid = episode_groups(np.asarray(d["frame"], dtype=np.int64))
        del d
        groups, sizes = np.unique(gid, return_counts=True)
        print("ABL_GROUPS src=%s n=%d groups=%d group_size_min=%d max=%d"
              % (name, n, len(groups), sizes.min(), sizes.max()), flush=True)
        if len(groups) < 2:
            raise SystemExit("cannot split %s: frames never reset, so no "
                             "episode boundary is recoverable" % name)
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(groups)
        n_val = max(1, int(round(len(groups) * args.val_frac)))
        val_g = set(order[:n_val].tolist())
        in_val = np.fromiter((int(g) in val_g for g in gid.tolist()),
                             dtype=bool, count=n)
        train_rows[name] = np.nonzero(~in_val)[0]
        write_subset([(path, train_rows[name], name)],
                     out_dir / ("train_%s.npz" % name))
        write_subset([(path, np.nonzero(in_val)[0], name)],
                     out_dir / ("val_%s.npz" % name))
        print("ABL_SPLIT src=%s train=%d val=%d val_mode=%s"
              % (name, len(train_rows[name]), int(in_val.sum()),
                 mode_hist(out_dir / ("val_%s.npz" % name))), flush=True)

    for spec in args.pool:
        name, _, rest = spec.partition(":")
        src_part, _, count = rest.rpartition(":")
        members = []
        for part in src_part.split(","):
            part = part.strip()
            if part == "mix":
                members.extend(srcs.keys())
            elif part in srcs:
                members.append(part)
            else:
                raise SystemExit("pool %s references unknown source %s"
                                 % (name, part))
        want = int(count)
        per = max(1, want // len(members)) if want else 0
        picked = []
        rng = np.random.default_rng(args.seed + 11 * len(members))
        for member in members:
            # rows are local to train_<member>.npz, which holds exactly
            # len(train_rows[member]) samples; the original file indices are not
            # valid there.
            rows = rng.permutation(len(train_rows[member]))
            if per:
                rows = rows[:per]
            picked.append((str(out_dir / ("train_%s.npz" % member)), rows,
                           member))
        out = out_dir / ("pool_%s.npz" % name)
        write_subset(picked, out)
        total = sum(len(r) for _, r, _ in picked)
        print("ABL_POOL name=%s rows=%d per_member=%d mode=%s"
              % (name, total, per or total, mode_hist(out)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
