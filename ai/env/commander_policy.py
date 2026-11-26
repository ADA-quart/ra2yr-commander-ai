"""Multi-head commander policy for the Native LAN executor."""
from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from .commander_contract import ACTION_HEADS
from .commander_observation import ENTITY_DIM, GRID_CHANNELS


class CommanderPolicy(nn.Module):
    """Entity + grid encoder with one logits head per contract field."""

    def __init__(self, global_dim: int = 16, hidden: int = 256,
                 max_slots: int = 4096) -> None:
        super().__init__()
        self.global_dim = int(global_dim)
        self.max_slots = int(max_slots)
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(GRID_CHANNELS, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(inplace=True),
        )
        self.entity_encoder = nn.Sequential(
            nn.Linear(ENTITY_DIM, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(128 + 64 * 2 + 64, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleDict({
            "mode": nn.Linear(hidden, ACTION_HEADS["mode"]),
            "group": nn.Linear(hidden, ACTION_HEADS["group"]),
            "unit_slot": nn.Linear(hidden, self.max_slots),
            "target_slot": nn.Linear(hidden, self.max_slots),
            "target_x": nn.Linear(hidden, ACTION_HEADS["target_x"]),
            "target_y": nn.Linear(hidden, ACTION_HEADS["target_y"]),
            "item_id": nn.Linear(hidden, ACTION_HEADS["item_id"]),
            "queue": nn.Linear(hidden, ACTION_HEADS["queue"]),
        })
        self.value = nn.Linear(hidden, 1)

    def forward(self, grid: torch.Tensor, entities: torch.Tensor,
                entity_mask: torch.Tensor,
                global_vec: torch.Tensor) -> tuple[dict[str, torch.Tensor],
                                                   torch.Tensor]:
        """Return per-head logits and a scalar value.

        ``entities`` is [B,N,ENTITY_DIM], ``entity_mask`` is [B,N] bool, and
        ``grid`` is [B,4,64,64].  Padding is masked out of the entity pool.
        """
        if grid.ndim != 4 or entities.ndim != 3:
            raise ValueError("grid/entities rank mismatch")
        g = self.grid_encoder(grid)
        e = self.entity_encoder(entities)
        mask = entity_mask.to(dtype=e.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        mean = (e * mask).sum(dim=1) / denom
        # A masked max avoids treating zero-padded entities as observations.
        neg = torch.finfo(e.dtype).min
        mx = (e.masked_fill(mask == 0, neg)).max(dim=1).values
        mx = torch.where(mask.sum(dim=1) > 0, mx, torch.zeros_like(mx))
        h = self.trunk(torch.cat(
            (g, mean, mx, self.global_encoder(global_vec)), dim=1))
        logits = {name: head(h) for name, head in self.heads.items()}
        return logits, self.value(h).squeeze(-1)


class CommanderActorCritic(CommanderPolicy):
    """Compatibility alias for training code that expects an actor-critic."""


def masked_logits(logits: Mapping[str, torch.Tensor],
                  masks: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Apply additive masks without mutating the model outputs."""
    out = {}
    for name, value in logits.items():
        m = masks.get(name)
        if m is None:
            out[name] = value
            continue
        m = m.to(device=value.device, dtype=torch.bool)
        out[name] = value.masked_fill(~m, -1.0e9)
    return out
