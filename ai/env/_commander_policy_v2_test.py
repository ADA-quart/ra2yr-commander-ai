"""Offline shape checks for the v2 spatial commander policy."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_policy_v2 import CommanderPolicyV2  # noqa: E402


def main() -> int:
    b, n = 2, 32
    model = CommanderPolicyV2(global_dim=16)
    logits, value = model(
        torch.randn(b, 4, 64, 64),
        torch.randn(b, n, 10),
        torch.ones(b, n, dtype=torch.bool),
        torch.randn(b, 16),
    )
    assert value.shape == (b,)
    assert logits["target_cell"].shape == (b, 64 * 64)
    assert logits["repeat"].shape == (b, 4)
    for name in ("mode", "group", "unit_slot", "target_slot", "item_id",
                 "queue"):
        assert logits[name].shape[0] == b
    print("COMMANDER_POLICY_V2_OK", len(logits),
          "cell_logits", logits["target_cell"].shape[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
