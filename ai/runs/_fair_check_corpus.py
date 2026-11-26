"""Read-only fairness re-check of a commander corpus npz.

`entity_flags` carries the raw per-object flags word the encoder was handed, so
`leaked` is the count of visible enemy rows whose `discovered` bit was never
set -- the quantity the R25 audit could only estimate from the coarse `known`
channel and which `FairObservationView.filter` guarantees at fine resolution.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.native_commander_adapter import OBJECT_DISCOVERED  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    args = ap.parse_args()
    with np.load(args.npz, allow_pickle=False) as data:
        if "entity_flags" not in data.files:
            print("FAIR_CHECK_UNAVAILABLE npz=%s" % args.npz)
            return 0
        obs_version = (int(np.asarray(data["obs_version"]).reshape(-1)[0])
                       if "obs_version" in data.files else 1)
        entities = np.asarray(data["entities"], dtype=np.float32)
        flags = np.asarray(data["entity_flags"], dtype=np.int32)
        alive = np.asarray(data["entity_mask"], dtype=bool)
    if flags.shape != alive.shape or entities.shape[:2] != alive.shape:
        print("FAIR_CHECK_SHAPE entities=%s mask=%s flags=%s"
              % (entities.shape, alive.shape, flags.shape))
        return 2
    enemy = alive & (entities[..., 1] == 0.0)
    # A live object always has bit 0 of its flags word (that bit is `alive`), so
    # flags == 0 can only mean the column was zero-filled by a merge of older
    # shards -- count it separately instead of reporting it as a leak.
    absent = enemy & (flags == 0)
    rows_enemy = int(np.count_nonzero(enemy & ~absent))
    flags_absent = int(np.count_nonzero(absent))
    discovered = int(np.count_nonzero(
        enemy & ~absent & ((flags & OBJECT_DISCOVERED) != 0)))
    leaked = rows_enemy - discovered
    print("FAIR_CHECK rows_enemy=%d discovered_set=%d leaked=%d "
          "flags_absent=%d obs_version=%d"
          % (rows_enemy, discovered, leaked, flags_absent, obs_version))
    return 1 if leaked else 0


if __name__ == "__main__":
    raise SystemExit(main())
