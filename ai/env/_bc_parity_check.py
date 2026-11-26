"""Offline parity check: does a BC checkpoint reproduce the teacher's modes?

PPO c1 spent 70% of its decisions on DEPLOY+HARVEST from its very first episode
(ep1: DEPLOY 0.366 / HARVEST 0.346 on env1, HARVEST 0.353 on env2), while the
expert file it was seeded from contains 4 HARVEST labels out of 3698.  `ep1` is a
value-only episode (`--value-warmup-episodes 1`), so that mixture is the BC prior
itself, not something PPO invented.  Either the prior really predicts those modes
from these observations, or the seed never took effect -- and the two have
completely different fixes, so measure it without a game process.

Both argmaxes are reported on purpose.  `masked_ce` trains *inside* the mask, so
the unmasked logits are never ordered and their argmax is not what the actor ever
sees; the masked column is the one that decides whether the BC seed is usable.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode  # noqa: E402
from env.commander_policy_v2 import build_policy, load_model_state  # noqa: E402
from env.train_commander_bc_v2 import CommanderBCDatasetV2, HEADS  # noqa: E402

NEG = -1e30


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(AI / "runs" / "commander_fix1.npz"))
    ap.add_argument("--model", default=str(AI / "runs" / "commander_bc_fix1.pt"))
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    ds = CommanderBCDatasetV2(args.data)
    c = torch.load(args.model, map_location="cpu", weights_only=True)
    model = build_policy(c, global_dim=int(ds[0][3].numel()))
    report = load_model_state(model, c["model"])
    print("PARITY_LOAD model=%s resized=%s fresh=%s samples=%d"
          % (args.model, report["resized"], report["fresh"], len(ds)),
          flush=True)
    model.eval()

    hit = collections.defaultdict(int)
    rawhit = collections.defaultdict(int)
    tot = collections.defaultdict(int)
    laws = collections.defaultdict(int)
    pred_masked = collections.Counter()
    pred_raw = collections.Counter()
    label_modes = collections.Counter()
    confusion = collections.Counter()
    with torch.no_grad():
        for ent, em, grid, glob, scenario, labels, masks in DataLoader(
                ds, batch_size=args.batch_size):
            logits, _ = model(grid, ent, em, glob, scenario)
            for name in HEADS:
                lab = labels[name].detach().cpu().numpy()
                legal = masks[name].detach().cpu().numpy() > 0
                raw = logits[name].detach().cpu().numpy()
                # -1 is "the teacher set no label for this head", so those rows
                # must not count as wrong predictions -- and indexing the mask with
                # -1 would silently read the last column.
                has = lab >= 0
                idx = np.clip(lab, 0, None)
                ok = has & legal[np.arange(len(lab)), idx]
                hit[name] += int(((raw + NEG * (~legal)).argmax(axis=1)[ok]
                                  == lab[ok]).sum())
                rawhit[name] += int((raw.argmax(axis=1)[ok] == lab[ok]).sum())
                tot[name] += int(ok.sum())
                laws[name] += int(legal.sum())
            legal_m = masks["mode"].detach().cpu().numpy() > 0
            raw_m = logits["mode"].detach().cpu().numpy()
            pm = (raw_m + NEG * (~legal_m)).argmax(axis=1)
            pr = raw_m.argmax(axis=1)
            lm = labels["mode"].detach().cpu().numpy()
            for p, q, l in zip(pm.tolist(), pr.tolist(), lm.tolist()):
                if int(l) < 0:
                    continue
                pred_masked[CommandMode(int(p)).name] += 1
                pred_raw[CommandMode(int(q)).name] += 1
                label_modes[CommandMode(int(l)).name] += 1
                confusion[(CommandMode(int(l)).name,
                           CommandMode(int(p)).name)] += 1

    n = max(1, sum(label_modes.values()))
    print("PARITY_TOP1_masked " + " ".join(
        "%s=%.3f" % (nm, hit[nm] / max(1, tot[nm])) for nm in HEADS), flush=True)
    print("PARITY_TOP1_raw " + " ".join(
        "%s=%.3f" % (nm, rawhit[nm] / max(1, tot[nm])) for nm in HEADS), flush=True)
    print("PARITY_LEGAL_PER_SAMPLE " + " ".join(
        "%s=%.1f" % (nm, laws[nm] / len(ds)) for nm in HEADS), flush=True)
    print("PARITY_LABEL_MODE %s" % {k: round(v / n, 3) for k, v in
                                    label_modes.most_common()}, flush=True)
    print("PARITY_PREDICTED_MODE_masked %s" % {k: round(v / n, 3) for k, v in
                                               pred_masked.most_common()},
          flush=True)
    print("PARITY_PREDICTED_MODE_raw %s" % {k: round(v / n, 3) for k, v in
                                            pred_raw.most_common()}, flush=True)
    print("PARITY_CONFUSION_TOP10")
    for (l, p), v in confusion.most_common(10):
        print("  label=%-9s -> pred=%-9s %d" % (l, p, v), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
