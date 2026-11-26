"""Offline shape/masking checks for the commander encoder and policy."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import ACTION_HEADS  # noqa: E402
from env.commander_observation import (CommanderObservationEncoder,  # noqa: E402
                                       CommanderObsConfig)
from env.commander_policy import CommanderPolicy, masked_logits  # noqa: E402


def main() -> int:
    houses = np.zeros((2, 16), dtype=np.uint32)
    houses[0, 0] = 0x100
    houses[0, 4] = 2
    objects = np.zeros((2, 16), dtype=np.uint32)
    objects[0, :7] = (0x1000, 0x3000, 0x100,
                      8 * 256, 9 * 256, 500, 1)
    objects[1, :7] = (0x2000, 0x3001, 0x200,
                      20 * 256, 20 * 256, 500, 1 | (1 << 8))
    snap = {
        "frame": 100, "stage": 2, "map_width": 32, "map_height": 32,
        "houses": houses, "objects": objects,
        "power_ratio": np.array([0.75, 0.5], dtype=np.float32),
    }
    grid = {
        "width": 32, "height": 32,
        "quick": np.ones((32, 32), dtype=np.uint8),
        "known": np.ones((32, 32), dtype=bool),
        "tiberium_value": np.zeros((32, 32), dtype=np.int32),
    }
    enc = CommanderObservationEncoder(
        CommanderObsConfig(max_entities=16), type_ids={0x3000: 3, 0x3001: 4})
    obs = enc.encode(snap, grid)
    assert obs["entities"].shape == (16, 10)
    assert obs["grid"].shape == (4, 64, 64)
    assert obs["global"].shape == (16,)
    assert obs["entity_mask"][:2].all()

    model = CommanderPolicy(global_dim=16, max_slots=ACTION_HEADS["unit_slot"])
    logits, value = model(
        torch.from_numpy(obs["grid"]).unsqueeze(0),
        torch.from_numpy(obs["entities"]).unsqueeze(0),
        torch.from_numpy(obs["entity_mask"]).unsqueeze(0),
        torch.from_numpy(obs["global"]).unsqueeze(0),
    )
    assert value.shape == (1,)
    for name, expected in ACTION_HEADS.items():
        assert logits[name].shape == (1, expected), (name, logits[name].shape)
    masks = {name: torch.ones_like(v, dtype=torch.bool)
             for name, v in logits.items()}
    masks["mode"][0, 0] = False
    masked = masked_logits(logits, masks)
    assert masked["mode"][0, 0] < -1e8
    print("COMMANDER_POLICY_OK",
          "entity_dim", obs["entities"].shape,
          "grid", obs["grid"].shape,
          "heads", len(logits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
