"""Merge BC shards without loading them into one training-time stream."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    keys = ("grid", "global_", "mask", "action", "reward",
            "frame", "reason")
    chunks = {k: [] for k in keys}
    actions = Counter()
    total = 0
    for p in args.data:
        d = np.load(p, allow_pickle=True)
        n = len(d["action"])
        total += n
        actions.update(d["action"].tolist())
        for k in keys:
            chunks[k].append(d[k])
        print("BC_MERGE_SHARD", p, "samples", n, flush=True)
    out = {
        "grid": np.concatenate(chunks["grid"]),
        "global_": np.concatenate(chunks["global_"]),
        "mask": np.concatenate(chunks["mask"]),
        "action": np.concatenate(chunks["action"]),
        "reward": np.concatenate(chunks["reward"]),
        "frame": np.concatenate(chunks["frame"]),
        "reason": np.concatenate(chunks["reason"]),
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    print("BC_MERGE_OK samples=%d path=%s actions=%s"
          % (total, path, dict(sorted(actions.items()))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
