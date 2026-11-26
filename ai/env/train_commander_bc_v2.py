"""Masked BC for commander contract v2 (joint cell + repeat)."""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import ACTION_HEADS  # noqa: E402
from env.commander_contract_v2 import ACTION_HEADS_V2  # noqa: E402
from env.commander_policy_v2 import (CommanderPolicyV2,  # noqa: E402
                                     RULE_CARD_DEFAULT, RULE_CARD_DIM,
                                     load_model_state, load_rule_card)


HEADS = ("mode", "group", "unit_slot", "target_slot", "target_cell",
         "item_id", "queue", "repeat")
CELL_GRID = 64
OUTCOMES = ("win", "loss", "timeout", "died", "running", "unknown")


def seed_run(seed: int) -> torch.Generator:
    """Seed every RNG this run can touch and return the DataLoader generator.

    Task 3 (#97) exists because run-to-run variance of a single draw turned out
    to be larger than the effect a paired A/B was judging (card-less control
    0.496 in-corpus `top1_item_id` against the deployed checkpoint's 0.623 at
    the same recipe and tier), so a run nobody can repeat cannot be compared
    with anything.

    The generator is the point of this function, not the four global seeds:
    `DataLoader(shuffle=True)` builds a `RandomSampler` that draws its permutation
    from the `generator` it is handed -- with `generator=None` it first pulls a
    seed off the global RNG, so the shuffle order is coupled to how many global
    draws happened before it rather than being pinned by it.  Handing over an
    explicit generator is what makes the batch ORDER reproducible; seeding only
    the globals is the classic false-repro.  `WeightedRandomSampler` takes the
    same argument and is seeded the same way for the balanced recipe.

    Not covered by seeding, and deliberately not worked around here: cuDNN/cuBLAS
    may pick non-deterministic reduction kernels for the conv backward on CUDA
    (`torch.use_deterministic_algorithms(True)` would force it, at a cost in
    speed and with hard errors on unsupported ops, which is a production change
    this task does not make).  `env/test_bc_seed.py` measures whether the bits
    actually reproduce on the device the arms run on.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def parse_outcome_weights(spec: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip().lower()
        if not sep or name not in OUTCOMES:
            raise SystemExit(
                "--outcome-weight entries must be NAME=FACTOR with NAME in %s"
                % (OUTCOMES,))
        try:
            factor = float(value)
        except ValueError:
            raise SystemExit("bad --outcome-weight factor: %r" % value)
        if factor < 0:
            raise SystemExit("--outcome-weight factors must be >= 0")
        out[name] = factor
    return out


def outcome_filter(outcomes: np.ndarray, returns: np.ndarray,
                   win_only: bool, drop_died: bool,
                   min_return: float | None) -> np.ndarray:
    keep = np.ones(len(outcomes), dtype=bool)
    if win_only:
        keep &= outcomes == "win"
    if drop_died:
        keep &= outcomes != "died"
    if min_return is not None:
        keep &= np.isfinite(returns) & (returns >= min_return)
    return keep


def coarse_cell(cell: np.ndarray) -> np.ndarray:
    out = np.full_like(cell, -1, dtype=np.int64)
    valid = cell >= 0
    x = cell % 512
    y = cell // 512
    out[valid] = (y[valid] // 8) * CELL_GRID + (x[valid] // 8)
    return out


def coarse_mask(mask: np.ndarray) -> np.ndarray:
    # mask: [N, 512*512] -> [N, 64*64]
    return mask.reshape(len(mask), 512, 512).reshape(
        len(mask), CELL_GRID, 8, CELL_GRID, 8).any(axis=(2, 4)).reshape(
            len(mask), CELL_GRID * CELL_GRID).astype(np.int8)


class CommanderBCDatasetV2(Dataset):
    def __init__(self, path: str | Path) -> None:
        data = np.load(path, allow_pickle=False)
        self.entities = np.asarray(data["entities"], dtype=np.float32)
        self.entity_mask = np.asarray(data["entity_mask"], dtype=bool)
        self.grid = np.asarray(data["grid"], dtype=np.float32)
        self.global_ = np.asarray(data["global_"], dtype=np.float32)
        obs_version = (int(np.asarray(data["obs_version"]).reshape(-1)[0])
                       if "obs_version" in data.files else 2)
        if obs_version < 3:
            # v2 smoke shards predate the building-count fix.  Recompute the
            # count-like globals from the entity tensors so training and the
            # deployment encoder use the same units.
            own = self.entities[:, :, 1] > 0.5
            kind = np.rint(self.entities[:, :, 6] * 5.0).astype(np.int64)
            alive = self.entity_mask
            self.global_[:, 2] = (own & (kind != 1) & alive).sum(axis=1) / 20.0
            self.global_[:, 3] = (own & (kind == 1) & alive).sum(axis=1) / 20.0
            self.global_[:, 4] = ((~own) & alive).sum(axis=1) / 20.0
        self.scenario = (np.asarray(data["scenario"], dtype=np.int64)
                         if "scenario" in data.files
                         else np.full(len(self.entities), 7,
                                      dtype=np.int64))
        self.labels = {
            name: np.asarray(data["label_" + name], dtype=np.int64)
            for name in HEADS
        }
        self.labels["target_cell"] = coarse_cell(
            self.labels["target_cell"])
        self.masks = {
            name: np.asarray(data["mask_" + name], dtype=bool)
            for name in HEADS
        }
        self.masks["target_cell"] = coarse_mask(
            self.masks["target_cell"]).astype(bool)
        # Shards recorded before outcome labels existed stay trainable; the
        # trainer's outcome filters treat "unknown"/NaN as unlabeled.
        self.outcomes = (np.asarray(data["episode_outcome"]).astype(str)
                         if "episode_outcome" in data.files
                         else np.full(len(self.entities), "unknown"))
        self.returns = (np.asarray(data["episode_return"], dtype=np.float32)
                        if "episode_return" in data.files
                        else np.full(len(self.entities), np.nan,
                                     dtype=np.float32))
        n = len(self.entities)
        if n == 0:
            raise ValueError("empty commander v2 dataset")
        for name in HEADS:
            if len(self.labels[name]) != n or len(self.masks[name]) != n:
                raise ValueError("head length mismatch: " + name)
        for name, arr in (("episode_outcome", self.outcomes),
                          ("episode_return", self.returns)):
            if len(arr) != n:
                raise ValueError("label length mismatch: " + name)

    def select(self, keep: np.ndarray) -> None:
        keep = np.asarray(keep, dtype=bool)
        n = len(self.entities)
        if keep.shape != (n,):
            raise ValueError("selection mask must have shape (%d,)" % n)
        if not keep.any():
            raise ValueError("selection removed every sample")
        self.entities = self.entities[keep]
        self.entity_mask = self.entity_mask[keep]
        self.grid = self.grid[keep]
        self.global_ = self.global_[keep]
        self.scenario = self.scenario[keep]
        self.outcomes = self.outcomes[keep]
        self.returns = self.returns[keep]
        self.labels = {k: v[keep] for k, v in self.labels.items()}
        self.masks = {k: v[keep] for k, v in self.masks.items()}

    def __len__(self) -> int:
        return len(self.entities)

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(self.entities[index]),
            torch.from_numpy(self.entity_mask[index]),
            torch.from_numpy(self.grid[index]),
            torch.from_numpy(self.global_[index]),
            int(self.scenario[index]),
            {name: int(self.labels[name][index]) for name in HEADS},
            {name: torch.from_numpy(self.masks[name][index])
             for name in HEADS},
        )


def masked_ce(logits: torch.Tensor, labels: torch.Tensor,
              masks: torch.Tensor, weight=None):
    labels = labels.long()
    valid = (labels >= 0) & (labels < logits.shape[1])
    if valid.any():
        safe = labels.clamp(0, logits.shape[1] - 1)
        valid &= masks.gather(1, safe.unsqueeze(1)).squeeze(1).bool()
    if not valid.any():
        return logits.sum() * 0.0, torch.tensor(0, device=logits.device)
    return F.cross_entropy(logits[valid], labels[valid],
                           weight=weight), valid.sum()


def weights(labels: np.ndarray, n: int, device: str):
    counts = np.bincount(labels[(labels >= 0) & (labels < n)],
                         minlength=n).astype(np.float64)
    present = counts > 0
    w = np.ones(n, dtype=np.float32)
    if present.any():
        w[present] = counts[present].sum() / (present.sum() *
                                              counts[present])
        w = np.clip(w, 0.25, 4.0)
    return torch.tensor(w, dtype=torch.float32, device=device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=str(AI / "runs" / "commander_bc_v2.pt"))
    ap.add_argument("--init", default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--scenario-dropout", type=float, default=0.2,
                    help="probability of replacing the scenario id with the "
                         "unknown id (7) during training")
    ap.add_argument("--no-scenario", action="store_true",
                    help="train a state-only policy (scenario id always 7)")
    ap.add_argument("--win-only", action="store_true",
                    help="train only on episodes that ended in a win")
    ap.add_argument("--drop-died", action="store_true",
                    help="drop episodes that ended with outcome=died")
    ap.add_argument("--min-return", type=float, default=None,
                    help="drop samples whose episode return is below this "
                         "value; unlabeled samples are dropped too")
    ap.add_argument("--outcome-weight", default=None,
                    help="comma-separated NAME=FACTOR (win, loss, timeout, "
                         "died, running, unknown), e.g. win=2,loss=0.5; "
                         "multiplies the mode-balanced sampler weight")
    ap.add_argument("--no-balance", action="store_true",
                    help="train on the natural label distribution: drop both "
                         "the inverse-frequency class weights and the "
                         "mode-balanced sampler.  The deployed actor is a "
                         "masked argmax, and balancing pushes that argmax "
                         "toward the rare modes whenever their mask entries "
                         "are legal, which is most states.")
    ap.add_argument("--balance-mode", action="store_true",
                    help="apply the inverse-frequency class weight to the "
                         "mode head only; with --no-balance the sampler and "
                         "every other head stay untouched")
    ap.add_argument("--rule-card", default=RULE_CARD_DEFAULT,
                    help="item_id -> rule-feature table (runs/"
                         "type_features.npz) injected into the entity encoder "
                         "and the item head; pass 'none' for the pre-card "
                         "architecture, which is what an old checkpoint was "
                         "trained with")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after this many optimiser steps (0 = no "
                         "limit); the smoke arms need a fixed, equal budget")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed for the global RNGs and the DataLoader shuffle "
                         "generator; the same value gives bit-identical weights "
                         "and the value is recorded in the checkpoint, so a "
                         "repeat arm is attributable and a single draw never is "
                         "again")
    args = ap.parse_args()
    gen = seed_run(args.seed)
    print("COMMANDER_V2_BC_SEED seed=%d device=%s shuffle_generator=1"
          % (args.seed, args.device), flush=True)
    if args.no_scenario:
        args.scenario_dropout = 1.0
    if not 0.0 <= args.scenario_dropout <= 1.0:
        raise SystemExit("--scenario-dropout must be in [0, 1]")
    outcome_weights = parse_outcome_weights(args.outcome_weight)
    ds = CommanderBCDatasetV2(args.data)
    total_samples = len(ds)
    print("COMMANDER_V2_BC_OUTCOMES %s" % dict(sorted(
        Counter(map(str, ds.outcomes)).items())), flush=True)
    finite = np.isfinite(ds.returns)
    if finite.any():
        print("COMMANDER_V2_BC_RETURN mean=%.2f min=%.2f max=%.2f"
              % (float(ds.returns[finite].mean()),
                 float(ds.returns[finite].min()),
                 float(ds.returns[finite].max())), flush=True)
    if args.win_only or args.drop_died or args.min_return is not None:
        keep = outcome_filter(ds.outcomes, ds.returns, args.win_only,
                              args.drop_died, args.min_return)
        if not keep.any():
            print("COMMANDER_V2_BC_FILTER_EMPTY kept=0/%d win_only=%d "
                  "drop_died=%d min_return=%s"
                  % (total_samples, args.win_only, args.drop_died,
                     args.min_return), flush=True)
            return 2
        ds.select(keep)
        print("COMMANDER_V2_BC_FILTER kept=%d/%d win_only=%d drop_died=%d "
              "min_return=%s"
              % (len(ds), total_samples, args.win_only, args.drop_died,
                 args.min_return), flush=True)
    mode_labels = ds.labels["mode"]
    counts = np.bincount(mode_labels[mode_labels >= 0],
                         minlength=ACTION_HEADS["mode"]).astype(np.float64)
    sw = np.ones(len(ds), dtype=np.float64)
    for mode, count in enumerate(counts):
        if count:
            sw[mode_labels == mode] = 1.0 / count
    if outcome_weights:
        matched = {}
        for name, factor in outcome_weights.items():
            hit = ds.outcomes == name
            matched[name] = int(hit.sum())
            if hit.any():
                sw[hit] *= factor
        if not any(matched.values()):
            raise SystemExit("--outcome-weight matched no samples: %s"
                             % matched)
        print("COMMANDER_V2_BC_OUTCOME_WEIGHT %s matched=%s"
              % (outcome_weights, matched), flush=True)
    if sw.sum() <= 0:
        raise SystemExit("sampler weights sum to zero")
    if args.no_balance:
        # generator= is what pins the batch order; shuffle=True alone would draw
        # a fresh sampler seed off the global RNG on every epoch.
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        generator=gen)
    else:
        sampler = WeightedRandomSampler(
            torch.as_tensor(sw, dtype=torch.double), len(ds), replacement=True,
            generator=gen)
        dl = DataLoader(ds, batch_size=args.batch_size, sampler=sampler)
    sample = ds[0]
    scenario_ids, scenario_counts = np.unique(ds.scenario, return_counts=True)
    print("COMMANDER_V2_BC_SCENARIOS %s" % dict(zip(
        scenario_ids.tolist(), scenario_counts.tolist())), flush=True)
    print("COMMANDER_V2_BC_SCENARIO_DROPOUT %.2f" %
          args.scenario_dropout, flush=True)
    print("COMMANDER_V2_BC_BALANCE %s" %
          ("none" if args.no_balance else "mode-balanced"), flush=True)
    if args.max_steps < 0:
        raise SystemExit("--max-steps must be >= 0")
    if args.rule_card.strip().lower() in ("none", "off", ""):
        card = card_known = None
        card_source = "none"
    else:
        card, card_known = load_rule_card(args.rule_card)
        card_source = args.rule_card
    init_ckpt = None
    if args.init:
        init_ckpt = torch.load(args.init, map_location="cpu",
                               weights_only=True)
        if card is None and init_ckpt.get("rule_card") is not None:
            # An --init checkpoint that was trained with a card defines the
            # architecture; silently rebuilding it card-less would put every
            # item-head tensor in `fresh` and throw the prior away.
            card = init_ckpt["rule_card"]
            card_known = init_ckpt.get("rule_card_known")
            card_source = "init:%s" % args.init
    if card is not None and card_known is None:
        # Log-only: the model carries no known buffer since fix round R1 (the
        # all-zero-unknown invariant is enforced by load_rule_card/the builder).
        card_known = card.detach().abs().sum(dim=-1) > 0
    print("COMMANDER_V2_BC_RULE_CARD source=%s dim=%s known=%s/%s"
          % (card_source, RULE_CARD_DIM if card is not None else 0,
             "n/a" if card_known is None else int(card_known.sum()),
             card.shape[0] if card is not None else 0), flush=True)
    model = CommanderPolicyV2(global_dim=int(sample[3].numel()),
                              rule_card=card).to(args.device)
    if init_ckpt is not None:
        report = load_model_state(model, init_ckpt["model"])
        print("COMMANDER_V2_INIT", args.init, "resized", report["resized"],
              "fresh", report["fresh"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    class_weights = {
        name: None if (args.no_balance and not (
            args.balance_mode and name == "mode")) else
        weights(ds.labels[name], ACTION_HEADS_V2[name], args.device)
        if name in ("mode", "group", "queue", "repeat") else None
        for name in HEADS
    }
    steps = 0
    loss_curve: list[float] = []
    stopped = False
    for epoch in range(args.epochs):
        totals = {name: 0.0 for name in HEADS}
        counts_out = {name: 0 for name in HEADS}
        for ent, em, grid, glob, scenario, labels, masks in dl:
            ent = ent.to(args.device)
            em = em.to(args.device)
            grid = grid.to(args.device)
            glob = glob.to(args.device)
            scenario = scenario.to(args.device)
            if args.scenario_dropout > 0:
                drop = torch.rand(scenario.shape, device=scenario.device) \
                    < args.scenario_dropout
                scenario = torch.where(
                    drop,
                    torch.full_like(scenario, 7),
                    scenario)
            labels = {k: v.to(args.device) for k, v in labels.items()}
            masks = {k: v.to(args.device) for k, v in masks.items()}
            logits, _ = model(grid, ent, em, glob, scenario)
            losses = []
            for name in HEADS:
                loss, n = masked_ce(logits[name], labels[name], masks[name],
                                     class_weights.get(name))
                if n:
                    losses.append(loss)
                    totals[name] += float(loss.detach()) * int(n)
                    counts_out[name] += int(n)
            if not losses:
                continue
            loss = sum(losses) / len(losses)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            steps += 1
            if args.max_steps:
                loss_curve.append(float(loss.detach()))
            if args.max_steps and steps >= args.max_steps:
                stopped = True
                break
        print("COMMANDER_V2_BC_EPOCH %d %s" % (
            epoch, " ".join("%s=%.3f" % (
                n, totals[n] / max(1, counts_out[n])) for n in HEADS)))
        if stopped:
            print("COMMANDER_V2_BC_STEP_LIMIT steps=%d/%d"
                  % (steps, args.max_steps), flush=True)
            break
    if args.max_steps and len(loss_curve) >= 40:
        # The smoke gate compares a fixed step budget, and 200 steps is less
        # than one epoch, so the epoch line cannot show whether it went down.
        win = len(loss_curve) // 10
        print("COMMANDER_V2_BC_LOSS window=%d head=%.4f tail=%.4f drop=%.4f"
              % (win, float(np.mean(loss_curve[:win])),
                 float(np.mean(loss_curve[-win:])),
                 float(np.mean(loss_curve[:win]) - np.mean(loss_curve[-win:]))),
              flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(),
               "global_dim": int(sample[3].numel()),
               "heads": list(HEADS),
               "seed": int(args.seed),
               "scenario_dropout": float(args.scenario_dropout),
               "scenario_mode": "none" if args.no_scenario else "conditioned",
               "balance": "none" if args.no_balance else "mode-balanced",
               "outcome_filter": {
                   "win_only": bool(args.win_only),
                   "drop_died": bool(args.drop_died),
                   "min_return": args.min_return,
                   "samples_total": int(total_samples),
                   "samples_kept": int(len(ds)),
               },
               "outcome_weights": outcome_weights,
               "outcome_counts": dict(sorted(
                   Counter(map(str, ds.outcomes)).items())),
               "data": str(args.data)}
    if args.max_steps:
        payload["max_steps"] = int(args.max_steps)
        payload["loss_curve"] = [float(v) for v in loss_curve]
    if card is not None:
        # The card defines the architecture, so it travels with the weights:
        # `build_policy` reads it back and an old card-less checkpoint simply
        # has no key here (which is what keeps it loading card-less).
        # Fix round R1: `rule_card_known` is NOT written any more -- nothing
        # consumes it; the npz keeps `known` for the audit line above.
        payload["rule_card"] = card.detach().cpu()
        payload["rule_card_dim"] = int(RULE_CARD_DIM)
        payload["rule_card_source"] = str(card_source)
    torch.save(payload, out)
    print("COMMANDER_V2_BC_SAVED", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
