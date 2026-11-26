"""Commander policy v2: spatial joint target cell + action repeat."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn as nn

from .commander_contract import ACTION_HEADS
from .commander_contract_v2 import ACTION_HEADS_V2
from .commander_observation import ENTITY_DIM, GRID_CHANNELS


CELL_GRID = 64
# Static rule table: cost / range / damage / armour / tech level per item id.
# It is the same information any LAN player can read out of the game files, so
# feeding it to the policy does not turn hidden state into a feature -- that is
# why it is allowed across the fairness line `entity_flags` may never cross.
# 45 = 34 scalars (session 29 + the second weapon slot, anti-* weights, guard
# range, occupancy and defense flags) + 11 armour multipliers.
RULE_CARD_DIM = 45
RULE_CARD_ROWS = int(ACTION_HEADS["item_id"])
RULE_CARD_DEFAULT = "runs/type_features.npz"


def _ai_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_rule_card(path: str | Path = RULE_CARD_DEFAULT
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Read the item_id -> rule-feature table produced by runs/_rules_obs_build.py.

    Returns ``(feats [1024, 29] float32, known [1024] bool)``.  Ids the builder
    could not resolve keep an all-zero row with ``known=False``; the mask is
    returned alongside the features so coverage stays auditable, and a row that
    carries values the builder did not resolve is an error, not a fallback --
    inventing prices for unknown ids would be exactly the imputation this card
    exists to avoid.
    """
    p = Path(path)
    if not p.is_absolute():
        p = _ai_root() / p
    if not p.is_file():
        raise FileNotFoundError("rule card not found: %s" % p)
    with np.load(p, allow_pickle=False) as data:
        feats = torch.from_numpy(np.asarray(data["feats"], dtype=np.float32))
        known = torch.from_numpy(np.asarray(data["known"]).astype(bool))
        dim = int(np.asarray(data["item_dim"]).reshape(-1)[0])
    if tuple(feats.shape) != (RULE_CARD_ROWS, RULE_CARD_DIM):
        raise ValueError("rule card shape mismatch: %s (want %s)"
                         % (tuple(feats.shape),
                            (RULE_CARD_ROWS, RULE_CARD_DIM)))
    if tuple(known.shape) != (RULE_CARD_ROWS,):
        raise ValueError("rule card known mask shape: %s" % (known.shape,))
    if dim != RULE_CARD_DIM:
        raise ValueError("rule card item_dim mismatch: %d != %d"
                         % (dim, RULE_CARD_DIM))
    unknown = ~known
    if not torch.equal(feats[unknown], torch.zeros_like(feats[unknown])):
        raise ValueError("rule card carries values for %d unresolved ids"
                         % int(unknown.sum()))
    return feats, known


def _type_index(entities: torch.Tensor,
                max_type_id: int = RULE_CARD_ROWS) -> torch.Tensor:
    """Recover the integer item_id from the dequantised type column.

    ``entities[..., 5]`` was written as ``min(item_id / max_type_id, 1.0)`` in
    float32 (CommanderObservationEncoder.encode), and every corpus id round-trips
    losslessly through ``round()``, so the card needs no new tensor and no new
    forward() argument.  Padding rows read id 0 and are dropped by the entity
    mask before they can reach a head.
    """
    return (entities[..., 5] * float(max_type_id)).round().long().clamp_(
        0, max_type_id - 1)


class CommanderPolicyV2(nn.Module):
    """Shared entity/global encoder with a spatial joint-cell head."""

    def __init__(self, global_dim: int = 16, hidden: int = 256,
                 max_slots: int = 4096,
                 rule_card: torch.Tensor | None = None) -> None:
        super().__init__()
        self.global_dim = int(global_dim)
        self.max_slots = int(max_slots)
        self.rule_dim = int(RULE_CARD_DIM) if rule_card is not None else 0
        if rule_card is not None:
            card = rule_card.detach().float()
            if tuple(card.shape) != (RULE_CARD_ROWS, RULE_CARD_DIM):
                raise ValueError("rule card shape mismatch: %s"
                                 % (tuple(card.shape),))
            # Fix round R1: no `rule_card_known` buffer.  The only invariant
            # it could have guarded -- unresolvable ids stay exactly zero --
            # is enforced where the data is read (`load_rule_card` raises, the
            # builder never writes an unknown row), and every consumer that
            # needs the mask (the trainer's log line) gets it from the npz.
            self.register_buffer("rule_card", card)
        self.grid_encoder = nn.Sequential(
            nn.Conv2d(GRID_CHANNELS, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.entity_encoder = nn.Sequential(
            nn.Linear(ENTITY_DIM + self.rule_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_dim, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 64), nn.ReLU(inplace=True),
        )
        self.scenario_embedding = nn.Embedding(8, 16)
        self.context_to_map = nn.Conv2d(64 + 64 + 16, 64, 1)
        self.cell_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=8, mode="bilinear",
                        align_corners=False),
            nn.Conv2d(64, 1, 1),
        )
        self.trunk = nn.Sequential(
            nn.Linear(64 * 2 + 64 + 80, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleDict({
            "mode": nn.Linear(hidden, ACTION_HEADS["mode"]),
            "group": nn.Linear(hidden, ACTION_HEADS["group"]),
            "unit_slot": nn.Linear(hidden, self.max_slots),
            "target_slot": nn.Linear(hidden, self.max_slots),
            "item_id": nn.Linear(hidden, ACTION_HEADS["item_id"]),
            "queue": nn.Linear(hidden, ACTION_HEADS["queue"]),
            "repeat": nn.Linear(hidden, ACTION_HEADS_V2["repeat"]),
        })
        if self.rule_dim:
            # Fix round R1 (controller ruling): the card ADDS structure, it
            # does not REPLACE the head.  The rank-29 bilinear form alone lost
            # in-corpus item top-1 (0.623 -> 0.442) because a 1024-way head
            # squeezed through 29 shared columns cannot memorise per-id quirks.
            # So the flat `heads.item_id` stays, and this term is added on top
            # of it.  `item_ctx` and `item_bias` start at exactly zero, which
            # makes the carded model identical to the card-less one at init --
            # a warm start from any existing checkpoint is undisturbed, and
            # the card can only ever earn its place through gradients.
            self.item_ctx = nn.Linear(hidden, RULE_CARD_DIM)
            nn.init.zeros_(self.item_ctx.weight)
            nn.init.zeros_(self.item_ctx.bias)
            self.item_bias = nn.Parameter(torch.zeros(ACTION_HEADS["item_id"]))
        self.value = nn.Linear(hidden, 1)

    def forward(self, grid: torch.Tensor, entities: torch.Tensor,
                entity_mask: torch.Tensor,
                global_vec: torch.Tensor,
                scenario: torch.Tensor | None = None
                ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        if grid.ndim != 4 or entities.ndim != 3:
            raise ValueError("grid/entities rank mismatch")
        fmap = self.grid_encoder(grid)
        if self.rule_dim:
            e = self.entity_encoder(torch.cat(
                (entities, self.rule_card[_type_index(entities)]), dim=-1))
        else:
            e = self.entity_encoder(entities)
        mask = entity_mask.to(dtype=e.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        mean = (e * mask).sum(dim=1) / denom
        neg = torch.finfo(e.dtype).min
        mx = e.masked_fill(mask == 0, neg).max(dim=1).values
        mx = torch.where(mask.sum(dim=1) > 0, mx, torch.zeros_like(mx))
        if scenario is None:
            scenario = torch.full((grid.shape[0],), 7,
                                  dtype=torch.long, device=grid.device)
        scenario = scenario.to(device=grid.device, dtype=torch.long)
        scenario = scenario.clamp(0, 7)
        context = torch.cat(
            (self.global_encoder(global_vec),
             self.scenario_embedding(scenario)), dim=1)
        fmap = self.context_to_map(torch.cat(
            (fmap, context.unsqueeze(-1).unsqueeze(-1).expand(
                -1, -1, fmap.shape[-2], fmap.shape[-1])), dim=1))
        cell = self.cell_head(fmap).flatten(1)
        # cell_head output is 64x64 after the 4x upsample.
        pooled = fmap.mean(dim=(-2, -1))
        h = self.trunk(torch.cat((pooled, mean, mx, context), dim=1))
        logits = {name: head(h) for name, head in self.heads.items()}
        if self.rule_dim:
            # Additive on top of the flat head, same 1024 columns as before,
            # so `masked_logits_v2` and `choose()` need no change at all.  At
            # init item_ctx/item_bias are zero and this line adds exactly 0.
            logits["item_id"] = (logits["item_id"]
                                 + self.item_ctx(h) @ self.rule_card.T
                                 + self.item_bias)
        logits["target_cell"] = cell
        return logits, self.value(h).squeeze(-1)


def build_policy(ckpt: Mapping[str, object], global_dim: int
                 ) -> CommanderPolicyV2:
    """Reconstruct the architecture a checkpoint was trained with.

    Every call site used to spell out ``CommanderPolicyV2(global_dim=...)``; with
    the rule card that line now decides the architecture, so it lives here once.
    A checkpoint recorded before this Task has no ``rule_card`` key, which builds
    the old card-less graph and keeps it byte-for-byte loadable.  A legacy
    ``rule_card_known`` key (written before fix round R1) is ignored: the model
    carries no such buffer; the all-zero-unknown invariant lives in
    ``load_rule_card``.
    """
    card = ckpt.get("rule_card")
    return CommanderPolicyV2(global_dim=int(global_dim), rule_card=card)


def masked_logits_v2(logits: Mapping[str, torch.Tensor],
                     masks: Mapping[str, torch.Tensor]
                     ) -> dict[str, torch.Tensor]:
    out = {}
    for name, value in logits.items():
        m = masks.get(name)
        if m is None:
            out[name] = value
            continue
        m = m.to(device=value.device, dtype=torch.bool)
        out[name] = value.masked_fill(~m, -1.0e9)
    return out


def load_model_state(model: nn.Module, state: Mapping[str, torch.Tensor]
                     ) -> dict[str, list[str]]:
    """Load a checkpoint whose categorical heads have since grown.

    Adding a ``CommandMode`` widens ``heads.mode``, so a strict load fails on
    tensors that are otherwise identical.  Existing rows copy over in order and
    the new rows inherit the head's mean row, so a freshly added action starts
    with no opinion rather than with a random bias.
    """
    report: dict[str, list[str]] = {"resized": [], "fresh": [],
                                    "unexpected": []}
    target = model.state_dict()
    merged = {}
    for name, value in target.items():
        source = state.get(name)
        if source is None:
            merged[name] = value
            report["fresh"].append(name)
            continue
        if tuple(source.shape) == tuple(value.shape):
            merged[name] = source
            continue
        if len(source.shape) != len(value.shape) or any(
                s > t for s, t in zip(source.shape, value.shape)):
            merged[name] = value
            report["fresh"].append(name)
            continue
        grown = value.clone()
        grown[tuple(slice(0, s) for s in source.shape)] = source
        if source.shape[0] and value.shape[0] > source.shape[0] and \
                tuple(value.shape[1:]) == tuple(source.shape[1:]):
            # A brand-new action row starts at the head's average opinion, not
            # at a random draw: a random logit would make DEPLOY look better or
            # worse than the trained modes for reasons that have nothing to do
            # with the state, and argmax evaluation would chase it.
            grown[slice(source.shape[0], None)] = source.mean(
                dim=0, keepdim=True)
        merged[name] = grown
        report["resized"].append(name)
    report["unexpected"] = [name for name in state if name not in target]
    model.load_state_dict(merged, strict=True)
    return report
