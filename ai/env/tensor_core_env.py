"""Batch Gym-like adapter for the ML-native Tensor Core.

The adapter is intentionally tensor-first: one call advances B matches and
returns `[B,9,H,W]` / `[B,D]` observations plus `[B]` rewards.  Finished rows
are reset in-place at the end of the same call, so a training loop never needs
to rebuild a batch or create a new process.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .tensor_core import (BUILDING, N_TYPES, EntityTypeSpec, TensorCore,
                          TensorCoreConfig, TensorState)


@dataclass
class TensorCoreBatchEnv:
    cfg: TensorCoreConfig
    seed: int = 0
    type_specs: Optional[tuple[EntityTypeSpec, ...]] = None

    def __post_init__(self) -> None:
        self.core = TensorCore(self.cfg, seed=self.seed,
                               type_specs=self.type_specs)
        self._prev_hp = self._team_hp(self.core.state)
        self._prev_money = self.core.state.money[:, 0].clone()

    @property
    def device(self) -> torch.device:
        return self.core.device

    @property
    def state(self) -> TensorState:
        return self.core.state

    def observe(self):
        return self.core.observe()

    def _team_hp(self, s: TensorState) -> torch.Tensor:
        P = self.cfg.players
        oh = F.one_hot(s.owner.clamp_min(0), P).float()
        hp_by_player = (oh * s.hp.unsqueeze(-1)).sum(dim=1)
        team_hp = torch.zeros((self.cfg.batch_size, 2),
                              dtype=torch.float32, device=self.device)
        team_hp.scatter_add_(1, s.player_team, hp_by_player)
        return team_hp

    def reset(self):
        self.core.reset()
        self._prev_hp = self._team_hp(self.core.state)
        self._prev_money = self.core.state.money[:, 0].clone()
        return self.observe()

    def step(self, entity_action: torch.Tensor,
             move_target: torch.Tensor,
             attack_target: torch.Tensor,
             build_type: torch.Tensor,
             build_x: Optional[torch.Tensor] = None,
             build_y: Optional[torch.Tensor] = None):
        core = self.core
        s = core.state
        prev_hp = self._prev_hp
        prev_money = self._prev_money
        core.step(entity_action, move_target, attack_target, build_type,
                  build_x=build_x, build_y=build_y)
        s = core.state
        hp = self._team_hp(s)
        enemy_loss = (prev_hp[:, 1] - hp[:, 1]).clamp_min(0.0)
        own_loss = (prev_hp[:, 0] - hp[:, 0]).clamp_min(0.0)
        money_delta = s.money[:, 0] - prev_money
        terminal = s.done
        win = (s.winner == 0)
        loss = (s.winner == 1)
        reward = (0.001 * enemy_loss - 0.0015 * own_loss
                  + 0.0001 * money_delta + 5.0 * win.float()
                  - 5.0 * loss.float())
        info = {
            "winner": s.winner.clone(),
            "done": terminal.clone(),
            "step": s.step.clone(),
        }
        obs = self.observe()
        # Auto-reset finished rows after computing the terminal reward.
        core.reset_rows(terminal)
        self._prev_hp = self._team_hp(core.state)
        self._prev_money = core.state.money[:, 0].clone()
        return obs, reward, terminal, info

