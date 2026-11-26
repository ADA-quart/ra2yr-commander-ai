"""Concatenate commander NPZ shards with identical contracts.

Fallback rows (``scenario-skip:*`` and coverage NOOPs) are not supervision
labels and are dropped by default.  The merge also emits an audit report so a
dataset's scenario/mode/group coverage is visible before training.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from .commander_contract import CommandMode, GroupMode
    from .commander_teacher import Scenario
except ImportError:  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from env.commander_contract import CommandMode, GroupMode
    from env.commander_teacher import Scenario


FALLBACK_PREFIXES = (
    "scenario-skip:",
    "coverage-unavailable:",
    "coverage-no-legal-target:",
    "scenario:unknown",
    "scenario:produce-build-unavailable",
    "harvest-not-applicable:",
)
SKIP_KEYS = {"obs_version", "contract_version"}
DEFAULT_FILLS = ("scenario", "reason", "frame", "episode_outcome",
                 "episode_return")


def _scalar(data, key: str, default: int) -> int:
    if key not in data.files:
        return int(default)
    return int(np.asarray(data[key]).reshape(-1)[0])


def _contract_version(data) -> int:
    if "contract_version" in data.files:
        return _scalar(data, "contract_version", 1)
    return 2 if "label_target_cell" in data.files else 1


def _fallback_mask(reasons: np.ndarray) -> np.ndarray:
    reasons = np.asarray(reasons).astype(str)
    keep = np.ones(len(reasons), dtype=bool)
    for prefix in FALLBACK_PREFIXES:
        keep &= ~np.char.startswith(reasons, prefix)
    return keep


def _fill_default(key: str, n: int):
    if key == "scenario":
        return np.full(n, 7, dtype=np.int64)
    if key == "reason":
        return np.full(n, "", dtype="<U1")
    if key == "frame":
        return np.zeros(n, dtype=np.int64)
    if key == "episode_outcome":
        return np.full(n, "unknown")
    if key == "episode_return":
        return np.full(n, np.nan, dtype=np.float32)
    return None


def _flags_width(chunks: dict) -> int:
    for key in ("entity_flags", "entities"):
        for arr in chunks.get(key, []):
            if arr is not None and np.asarray(arr).ndim in (2, 3):
                return int(np.asarray(arr).shape[1])
    return 0


def _named_counts(values: np.ndarray, enum) -> dict[str, int]:
    if values.size == 0:
        return {}
    uniq, counts = np.unique(values, return_counts=True)
    out = {}
    for value, count in zip(uniq, counts):
        try:
            name = enum(int(value)).name
        except (ValueError, AttributeError):
            name = str(int(value))
        out[name] = int(count)
    return out


def _scenario_counts(values: np.ndarray) -> dict[str, int]:
    if values.size == 0:
        return {}
    uniq, counts = np.unique(values, return_counts=True)
    out = {}
    for value, count in zip(uniq, counts):
        try:
            name = Scenario(int(value)).name
        except ValueError:
            name = "UNKNOWN" if int(value) == 7 else str(int(value))
        out[name] = int(count)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-fallback", action="store_true",
                    help="keep scenario/coverage fallback NOOP rows")
    ap.add_argument("--report", default=None,
                    help="audit JSON path (default: <out>.audit.json)")
    args = ap.parse_args()

    chunks: dict[str, list[np.ndarray | None]] = {}
    shard_counts: list[dict] = []
    keeps: list[np.ndarray] = []
    dropped_reasons: Counter = Counter()
    total_before = total_dropped = 0
    contract = None
    out_obs = None

    for index, name in enumerate(args.data):
        with np.load(name, allow_pickle=False) as data:
            n = len(data["action"])
            shard_contract = _contract_version(data)
            obs_version = _scalar(data, "obs_version", 1)
            if contract is None:
                contract = shard_contract
                out_obs = 3 if contract == 2 else 2
            elif shard_contract != contract:
                raise SystemExit(
                    "refusing to mix contract v%d and v%d: %s"
                    % (contract, shard_contract, name))
            out_obs = max(out_obs, obs_version)
            reasons = (np.asarray(data["reason"]).astype(str)
                       if "reason" in data.files
                       else np.full(n, "", dtype="<U1"))
            keep = (np.ones(n, dtype=bool) if args.keep_fallback
                    else _fallback_mask(reasons))
            keeps.append(keep)
            dropped = int((~keep).sum())
            total_before += n
            total_dropped += dropped
            for reason, kept in zip(reasons[~keep], keep[~keep]):
                dropped_reasons[str(reason)] += 1
            shard_counts.append({
                "path": str(name),
                "samples": n,
                "kept": int(keep.sum()),
                "dropped": dropped,
            })
            for key in data.files:
                if key in SKIP_KEYS:
                    continue
                arr = np.asarray(data[key])
                if len(arr) != n:
                    raise SystemExit("shard %s: %s length %d != %d"
                                     % (name, key, len(arr), n))
                if key == "global_":
                    arr = arr.astype(np.float32).copy()
                    if obs_version < 2 and arr.ndim == 2 and \
                            arr.shape[1] >= 5:
                        arr[:, 2] *= 10.0
                        arr[:, 3] *= 5.0
                        arr[:, 4] *= 10.0
                arr = arr[keep]
                chunks.setdefault(key, [None] * len(args.data))[index] = arr

    if contract is None:
        raise SystemExit("no shards")

    out_arrays = {}
    flags_missing = 0
    for key, arrays in chunks.items():
        missing = [i for i, value in enumerate(arrays) if value is None]
        if missing:
            if key == "entity_flags":
                width = _flags_width(chunks)
                for i in missing:
                    arrays[i] = np.zeros((int(keeps[i].sum()), width),
                                         dtype=np.int32)
                flags_missing += len(missing)
            elif key not in DEFAULT_FILLS:
                raise SystemExit("missing %s in shard index %s"
                                 % (key, missing))
            else:
                for i in missing:
                    arrays[i] = _fill_default(key, int(keeps[i].sum()))
        out_arrays[key] = np.concatenate(arrays)
    if "entity_flags" in chunks:
        print("MERGE_FLAGS missing=%d" % flags_missing)

    if "scenario" not in out_arrays:
        out_arrays["scenario"] = np.full(
            int(len(out_arrays["action"])), 7, dtype=np.int64)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, **out_arrays,
        obs_version=np.asarray([out_obs], dtype=np.int64),
        contract_version=np.asarray([contract], dtype=np.int64))

    kept = int(len(out_arrays["action"]))
    audit = {
        "contract_version": int(contract),
        "obs_version": int(out_obs),
        "samples_before": int(total_before),
        "samples_kept": kept,
        "samples_dropped": int(total_dropped),
        "dropped_reasons": dict(dropped_reasons.most_common()),
        "scenario": _scenario_counts(out_arrays.get("scenario",
                                                    np.zeros(0))),
        "mode": _named_counts(out_arrays.get("label_mode", np.zeros(0)),
                              CommandMode),
        "group": _named_counts(out_arrays.get("label_group", np.zeros(0)),
                               GroupMode),
        "shards": shard_counts,
    }
    if "episode_outcome" in out_arrays:
        audit["episode_outcome"] = {
            str(name): int(count) for name, count in
            Counter(out_arrays["episode_outcome"].astype(str)).most_common()}
    if "episode_return" in out_arrays:
        returns = out_arrays["episode_return"].astype(np.float64)
        finite = returns[np.isfinite(returns)]
        if finite.size:
            audit["episode_return"] = {
                "mean": float(finite.mean()),
                "min": float(finite.min()),
                "max": float(finite.max()),
                "labeled": int(finite.size),
            }
    report = Path(args.report) if args.report else out.with_suffix(
        ".audit.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(audit, indent=2, sort_keys=True),
                      encoding="utf-8")
    print("COMMANDER_MERGE_OK samples=%d dropped=%d contract=%d path=%s"
          % (kept, total_dropped, contract, out))
    print("COMMANDER_MERGE_AUDIT", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
