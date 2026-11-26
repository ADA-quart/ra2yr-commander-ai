"""Attach a scenario id to a legacy v2 shard before merging.

Legacy only: the tag is not validated against the sampled state.  New
scenario data must be recorded with ``choose_scenario_action`` gating.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scenario", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-legacy", action="store_true",
                    help="tag an old shard even though the scenario id is "
                         "not verified against the state")
    args = ap.parse_args()
    if not args.allow_legacy:
        print("COMMANDER_SCENARIO_TAG_REFUSED: scenario ids must come from "
              "state-gated recording; pass --allow-legacy for an old shard")
        return 2
    data = np.load(args.data, allow_pickle=False)
    payload = {k: data[k] for k in data.files if k != "scenario"}
    payload["scenario"] = np.full(len(data["action"]), args.scenario,
                                  dtype=np.int64)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print("COMMANDER_SCENARIO_TAGGED", out, len(data["action"]), args.scenario)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
