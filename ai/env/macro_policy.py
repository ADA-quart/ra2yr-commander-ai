"""Small macro-policy used by the first Native behavior-cloning baseline."""
from __future__ import annotations

import torch
import torch.nn as nn

from .actions import N_ACTIONS


class MacroPolicy(nn.Module):
    """CNN over the 9x64x64 grid plus the Native global vector."""

    def __init__(self, global_dim: int = 22, hidden: int = 128) -> None:
        super().__init__()
        self.global_dim = int(global_dim)
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 64, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, N_ACTIONS),
        )

    def forward(self, grid: torch.Tensor,
                global_vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat(
            (self.grid_encoder(grid), self.global_encoder(global_vec)),
            dim=1))


class MacroActorCritic(nn.Module):
    """MacroPolicy backbone with a PPO value head."""

    def __init__(self, n_actions: int, global_dim: int = 22,
                 hidden: int = 128) -> None:
        super().__init__()
        self.global_dim = int(global_dim)
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 64, hidden),
            nn.ReLU(inplace=True),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, grid: torch.Tensor, global_vec: torch.Tensor):
        h = self.trunk(torch.cat(
            (self.grid_encoder(grid), self.global_encoder(global_vec)),
            dim=1))
        return self.pi(h), self.v(h).squeeze(-1)

