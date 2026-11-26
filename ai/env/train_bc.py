"""Train the first macro behavior-cloning checkpoint from recorded Native data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.actions import N_ACTIONS, action_names  # noqa: E402
from env.macro_policy import MacroActorCritic, MacroPolicy  # noqa: E402
from env.ppo_train import ActorCritic  # noqa: E402


def load_dataset(paths: list[Path]):
    grids, globs, masks, actions = [], [], [], []
    for path in paths:
        d = np.load(path, allow_pickle=True)
        grids.append(d["grid"])
        globs.append(d["global_"])
        masks.append(d["mask"])
        actions.append(d["action"])
    return (
        torch.from_numpy(np.concatenate(grids).astype(np.float32)),
        torch.from_numpy(np.concatenate(globs).astype(np.float32)),
        torch.from_numpy(np.concatenate(masks).astype(np.int8)),
        torch.from_numpy(np.concatenate(actions).astype(np.int64)),
    )


def masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(mask <= 0, -1e9)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="runs/bc_macro_v0.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--arch", choices=["macro", "macro_ac", "actorcritic"],
                    default="macro")
    ap.add_argument("--device", default="cuda"
                    if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    grid, glob, mask, action = load_dataset(
        [Path(p) for p in args.data])
    n = len(action)
    perm = torch.randperm(n)
    val_n = max(1, int(n * 0.2))
    val_idx, train_idx = perm[:val_n], perm[val_n:]
    grid, glob = grid.to(dev), glob.to(dev)
    mask, action = mask.to(dev), action.to(dev)
    train_idx = train_idx.to(dev)
    val_idx = val_idx.to(dev)

    counts = torch.bincount(action[train_idx], minlength=N_ACTIONS).float()
    weights = torch.where(
        counts > 0, counts.sum() / counts.clamp_min(1.0),
        torch.ones_like(counts))
    weights = (weights / weights.mean()).to(dev)
    print("BC_DATA samples=%d train=%d val=%d global=%d"
          % (n, len(train_idx), len(val_idx), glob.shape[1]), flush=True)
    print("BC_COUNTS", {action_names()[i]: int(c)
                        for i, c in enumerate(counts.cpu())}, flush=True)

    if args.arch == "macro_ac":
        model = MacroActorCritic(N_ACTIONS, glob.shape[1]).to(dev)
    elif args.arch == "actorcritic":
        model = ActorCritic(N_ACTIONS, glob.shape[1]).to(dev)
    else:
        model = MacroPolicy(global_dim=glob.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        # The teacher data is still sparse.  Balance classes per epoch so
        # HOLD/DEFEND are not drowned by the more common ATTACK samples.
        by_class = [train_idx[action[train_idx] == k]
                    for k in range(N_ACTIONS)]
        by_class = [x for x in by_class if len(x)]
        per_class = max(len(x) for x in by_class)
        order = torch.cat([
            x[torch.randint(0, len(x), (per_class,))]
            for x in by_class
        ])
        order = order[torch.randperm(len(order))]
        total_loss = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            if args.arch in ("actorcritic", "macro_ac"):
                logits, _ = model(grid[idx], glob[idx])
            else:
                logits = model(grid[idx], glob[idx])
            logits = masked_logits(logits, mask[idx])
            loss = F.cross_entropy(logits, action[idx], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            if args.arch in ("actorcritic", "macro_ac"):
                logits, _ = model(grid[val_idx], glob[val_idx])
            else:
                logits = model(grid[val_idx], glob[val_idx])
            logits = masked_logits(logits, mask[val_idx])
            pred = logits.argmax(1)
            acc = float((pred == action[val_idx]).float().mean())
        acc_all = 0.0
        with torch.no_grad():
            if args.arch in ("actorcritic", "macro_ac"):
                all_logits, _ = model(grid, glob)
            else:
                all_logits = model(grid, glob)
            all_pred = masked_logits(all_logits, mask).argmax(1)
            acc_all = float((all_pred == action).float().mean())
        if epoch == 1 or epoch % 5 == 0 or acc > best:
            print("BC_EPOCH epoch=%d loss=%.4f val_acc=%.3f all_acc=%.3f"
                  % (epoch, total_loss / len(train_idx), acc, acc_all),
                  flush=True)
        best = max(best, acc)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "global_dim": int(glob.shape[1]),
        "n_actions": N_ACTIONS,
        "steps": 0,
        "arch": args.arch,
        "val_acc": best,
        "samples": n,
        "data": [str(p) for p in args.data],
    }, out)
    print("BC_TRAIN_OK path=%s best_val_acc=%.3f samples=%d"
          % (out, best, n), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
