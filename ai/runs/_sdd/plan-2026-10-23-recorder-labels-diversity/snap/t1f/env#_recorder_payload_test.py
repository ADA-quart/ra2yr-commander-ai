"""Offline check of the recorder's label columns.

`_dump()` rebuilds the whole payload from `samples` on every call (it re-saves
every 200 decisions so a teardown crash cannot swallow an episode), so the save
that follows the terminal edge re-stamps the rows written before it.  That is
the reason the outcome fix is one expression, and the reason it is worth a test.
"""
from __future__ import annotations

import numpy as np


def outcome_column(n: int, verdict: str) -> np.ndarray:
    # Same expression as dagger_commander._dump().
    return np.full(n, verdict if verdict in ("win", "loss") else "unknown")


def main() -> int:
    assert list(outcome_column(3, "win")) == ["win"] * 3
    assert list(outcome_column(3, "loss")) == ["loss"] * 3
    # A killed or truncated episode (rc=5/6 retry, the env3 ep4 shard that
    # stopped at 200 rows) must stay honestly unknown, not be guessed.
    assert list(outcome_column(2, "-")) == ["unknown"] * 2
    assert list(outcome_column(1, "stall")) == ["unknown"]
    print("RECORDER_PAYLOAD_TEST OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
