"""Masked multi-head behavior cloning for the commander contract."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import ACTION_HEADS  # noqa: E402
from env.commander_policy import CommanderPolicy, masked_logits  # noqa: E402


HEAD_NAMES = ("mode", "group", "unit_slot", "target_slot",
              "target_x", "target_y", "item_id", "queue")


class CommanderBCDataset(Dataset):
    def __init__(self, path: str | Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.entities = np.asarray(data["entities"], dtype=np.float32)
        self.entity_mask = np.asarray(data["entity_mask"], dtype=bool)
        self.grid = np.asarray(data["grid"], dtype=np.float32)
        self.global_ = np.asarray(data["global_"], dtype=np.float32)
        # v1 encoded counts with /200 or /100; v2 uses /20.  Old shards are
        # upscaled here so the training set and deployment encoder agree.
        version = int(np.asarray(data["obs_version"]).reshape(-1)[0]) \
            if "obs_version" in data.files else 1
        if version < 2 and self.global_.shape[1] >= 5:
            self.global_[:, 2] *= 10.0
            self.global_[:, 3] *= 5.0
            self.global_[:, 4] *= 10.0
        self.labels = {
            name: np.asarray(data["label_" + name], dtype=np.int64)
            for name in HEAD_NAMES
        }
        self.masks = {
            name: np.asarray(data["mask_" + name], dtype=bool)
            for name in HEAD_NAMES
        }
        n = len(self.entities)
        if n == 0:
            raise ValueError("empty commander dataset")
        for name in HEAD_NAMES:
            if len(self.labels[name]) != n or len(self.masks[name]) != n:
                raise ValueError("head length mismatch: " + name)

    def __len__(self) -> int:
        return len(self.entities)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.entities[index]),
            torch.from_numpy(self.entity_mask[index]),
            torch.from_numpy(self.grid[index]),
            torch.from_numpy(self.global_[index]),
            {name: int(self.labels[name][index]) for name in HEAD_NAMES},
            {name: torch.from_numpy(self.masks[name][index])
             for name in HEAD_NAMES},
        )


def masked_ce(logits: torch.Tensor, labels: torch.Tensor,
              masks: torch.Tensor,
              class_weights: torch.Tensor | None = None
              ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (loss, valid_count) for one categorical head."""
    labels = labels.long()
    valid = (labels >= 0) & (labels < logits.shape[1])
    if valid.any():
        safe = labels.clamp(0, logits.shape[1] - 1)
        selected = masks.gather(1, safe.unsqueeze(1)).squeeze(1)
        valid &= selected.bool()
    if not valid.any():
        return logits.sum() * 0.0, torch.tensor(0, device=logits.device)
    return F.cross_entropy(logits[valid], labels[valid],
                           weight=class_weights), valid.sum()


def inverse_frequency_weights(labels: np.ndarray, n_classes: int,
                              device: str) -> torch.Tensor:
    counts = np.zeros(n_classes, dtype=np.float64)
    valid = (labels >= 0) & (labels < n_classes)
    if valid.any():
        counts += np.bincount(labels[valid], minlength=n_classes)
    present = counts > 0
    weights = np.ones(n_classes, dtype=np.float32)
    if present.any():
        weights[present] = (counts[present].sum() /
                            (present.sum() * counts[present]))
        weights = np.clip(weights, 0.25, 4.0)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(AI / "runs" / "commander_bc.pt"))
    ap.add_argument("--init", default=None,
                    help="optional checkpoint to warm-start the BC model")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    ds = CommanderBCDataset(args.data)
    mode_labels = ds.labels["mode"]
    mode_counts = np.bincount(mode_labels[mode_labels >= 0],
                              minlength=ACTION_HEADS["mode"]).astype(
                                  np.float64)
    sample_weights = np.ones(len(ds), dtype=np.float64)
    for mode, count in enumerate(mode_counts):
        if count > 0:
            sample_weights[mode_labels == mode] = 1.0 / count
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(ds), replacement=True)
    dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler,
                    num_workers=0)
    sample = ds[0]
    global_dim = int(sample[3].numel())
    model = CommanderPolicy(global_dim=global_dim).to(args.device)
    if args.init:
        init = torch.load(args.init, map_location="cpu")
        init_dim = int(init.get("global_dim", global_dim))
        if init_dim != global_dim:
            raise ValueError("init checkpoint global_dim mismatch")
        model.load_state_dict(init["model"])
        print("COMMANDER_BC_INIT", args.init)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    class_weights = {
        name: inverse_frequency_weights(ds.labels[name], ACTION_HEADS[name],
                                        args.device)
        if name in ("mode", "group", "queue") else None
        for name in HEAD_NAMES
    }
    for epoch in range(args.epochs):
        model.train()
        totals = {name: 0.0 for name in HEAD_NAMES}
        counts = {name: 0 for name in HEAD_NAMES}
        for entities, entity_mask, grid, glob, labels, masks in dl:
            entities = entities.to(args.device)
            entity_mask = entity_mask.to(args.device)
            grid = grid.to(args.device)
            glob = glob.to(args.device)
            labels = {k: v.to(args.device) for k, v in labels.items()}
            masks = {k: v.to(args.device) for k, v in masks.items()}
            logits, _ = model(grid, entities, entity_mask, glob)
            logits = masked_logits(logits, masks)
            losses = []
            for name in HEAD_NAMES:
                loss, count = masked_ce(logits[name], labels[name],
                                         masks[name],
                                         class_weights.get(name))
                if float(count) > 0:
                    losses.append(loss)
                    totals[name] += float(loss.detach()) * int(count)
                    counts[name] += int(count)
            if not losses:
                continue
            loss = sum(losses) / len(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        print("COMMANDER_BC_EPOCH epoch=%d %s" % (
            epoch,
            " ".join("%s=%.4f" % (n, totals[n] / max(1, counts[n]))
                     for n in HEAD_NAMES)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "global_dim": global_dim,
        "heads": list(HEAD_NAMES),
        "data": str(args.data),
    }, out)
    print("COMMANDER_BC_SAVED", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
