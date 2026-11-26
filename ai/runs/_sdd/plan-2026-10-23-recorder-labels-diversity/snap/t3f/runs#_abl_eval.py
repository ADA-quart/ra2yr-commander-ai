"""Score BC checkpoints on named validation sets: masked CE, masked TOP1/TOP5,
label coverage, mode mix.

This is the three-tier gate's measurement tool.  `train_commander_bc_v2.py` only
reports *train* epoch losses, so every "the model got better" claim so far was an
in-sample number; and `_bc_parity_check.py` reproduces labels for one fixed
corpus.  Here both sides are arguments, so the same checkpoint can be scored on
in-corpus / near / held-out tiers and the rows kept separate.

TOP1 is reported on the *masked* argmax because `masked_ce` trains inside the
mask -- the unmasked logits are never ordered, so their argmax is not what the
deployed actor ever sees.

TOP1 alone cannot tell "this head has no supervision in this set" from "this
head is badly ranked": both print 0.000.  `ABL_COV` therefore prints, per head,
`labelled/distinct/mean legal columns` over the whole validation set, and the
wide heads (>= 256 columns, where TOP1 is meaningless at a few hundred labels)
additionally get a masked TOP5.  `target_cell` is measured on the coarse
64x64 (4096-column) grid because that is the grid `CommanderBCDatasetV2`
trains on, so its `leg` is not the fine-grid number quoted in the corpus audit.

Usage:
  python runs/_abl_eval.py --model v500=runs/abl/bc_v500.pt \
      --val incorpus=runs/abl/val_old.npz --val heldout=runs/abl/val_c4.npz
"""
from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode  # noqa: E402
from env.commander_policy_v2 import CommanderPolicyV2, load_model_state  # noqa: E402
from env.train_commander_bc_v2 import (  # noqa: E402
    CommanderBCDatasetV2, HEADS, masked_ce)

NEG = -1e30


def resolve(spec: str) -> tuple[str, str]:
    name, _, path = spec.partition("=")
    if not path:
        raise SystemExit("expected NAME=path, got " + spec)
    return name, path if Path(path).is_absolute() else str(AI / path)


@torch.no_grad()
def score(model: torch.nn.Module, ds: CommanderBCDatasetV2, device: str,
          batch_size: int) -> dict:
    tot = {n: 0.0 for n in HEADS}
    cnt = {n: 0 for n in HEADS}
    hit = {n: 0 for n in HEADS}
    legal = {n: 0 for n in HEADS}
    top5 = {n: 0 for n in HEADS}
    # Top-5 is only informative on the wide heads; on a handful of columns it
    # says nothing that top-1 does not already say.
    wide_n = {n: 5 if ds.masks[n].shape[1] >= 256 else 0 for n in HEADS}
    # Coverage is a property of the whole set, not of a batch, so it is pure
    # numpy outside the loop: head -> (labelled, distinct, mean legal columns).
    # `labelled` counts rows with label >= 0; top-1/top-5 divide by the rows
    # that are also inside their own mask, so the two are the same subset as
    # long as no label falls outside its mask (bc3: none do).
    cov = {}
    for name in HEADS:
        vals = np.asarray(ds.labels[name])
        labelled = vals[vals >= 0]
        cov[name] = (int(labelled.size), int(np.unique(labelled).size),
                     int(np.asarray(ds.masks[name]).sum(1).mean()))
    pred_mode: collections.Counter = collections.Counter()
    label_mode: collections.Counter = collections.Counter()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    for ent, em, grid, glob, scenario, labels, masks in dl:
        ent = ent.to(device)
        em = em.to(device)
        grid = grid.to(device)
        glob = glob.to(device)
        scenario = scenario.to(device)
        logits, _ = model(grid, ent, em, glob, scenario)
        for name in HEADS:
            lab = labels[name].to(device)
            msk = masks[name].to(device)
            loss, n = masked_ce(logits[name], lab, msk)
            tot[name] += float(loss) * int(n)
            cnt[name] += int(n)
            ok = (lab >= 0) & msk.gather(
                1, lab.clamp(0, logits[name].shape[1] - 1).unsqueeze(1)
            ).squeeze(1).bool()
            if not ok.any():
                continue
            pred = (logits[name] + NEG * (~msk)).argmax(dim=1)
            hit[name] += int((pred[ok] == lab[ok]).sum())
            if wide_n[name]:
                picks = (logits[name] + NEG * (~msk)).topk(5, dim=1)[1]
                top5[name] += int((picks[ok] == lab[ok, None])
                                  .any(dim=1).sum())
            legal[name] += int(ok.sum())
            if name == "mode":
                for p, l in zip(pred[ok].tolist(), lab[ok].tolist()):
                    pred_mode[CommandMode(int(p)).name] += 1
                    label_mode[CommandMode(int(l)).name] += 1
    m = max(sum(pred_mode.values()), 1)
    return {
        "ce": {n: tot[n] / max(1, cnt[n]) for n in HEADS},
        "top1": {n: hit[n] / max(1, legal[n]) for n in HEADS},
        "top5": {n: top5[n] / max(1, legal[n]) for n in HEADS if wide_n[n]},
        "cov": cov,
        "labelled": legal["mode"],
        "pred_mode": {k: round(v / m, 3) for k, v in pred_mode.most_common()},
        "label_mode": {k: round(v / m, 3) for k, v in label_mode.most_common()},
        "collapse": max(pred_mode.values()) / m if pred_mode else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True,
                    help="NAME=path.pt (repeatable)")
    ap.add_argument("--val", action="append", required=True,
                    help="TIER=path.npz (repeatable; TIER names the tier)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    models = [resolve(s) for s in args.model]
    vals = [resolve(s) for s in args.val]
    data: dict[str, tuple[str, CommanderBCDatasetV2]] = {}
    for name, path in vals:
        ds = CommanderBCDatasetV2(path)
        data[name] = (path, ds)
        print("ABL_VAL tier=%s path=%s n=%d" % (name, path, len(ds)),
              flush=True)

    for name, path in models:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        first = True
        for tier, (vpath, ds) in data.items():
            model = CommanderPolicyV2(
                global_dim=int(ds[0][3].numel())).to(args.device)
            report = load_model_state(model, ckpt["model"])
            if first:
                print("ABL_MODEL model=%s global_dim=%d load=%s"
                      % (name, int(ds[0][3].numel()),
                         {k: v for k, v in report.items()
                          if not isinstance(v, (list, dict)) or len(v) == 0}),
                      flush=True)
                first = False
            model.eval()
            t0 = time.time()
            r = score(model, ds, args.device, args.batch_size)
            cov = r["cov"]
            print("ABL_EVAL model=%s tier=%s n=%d %s %s"
                  % (name, tier, r["labelled"],
                     " ".join("top1_%s=%.3f" % (h, r["top1"][h])
                              for h in HEADS),
                     " ".join("top5_%s=%.3f" % (h, r["top5"][h])
                              for h in HEADS if h in r["top5"])), flush=True)
            print("ABL_COV model=%s tier=%s %s" % (name, tier, " ".join(
                "%s=%d/%d/leg%.0f" % (h, cov[h][0], cov[h][1], cov[h][2])
                for h in HEADS)), flush=True)
            print("ABL_CE model=%s tier=%s %s (%.0fs)"
                  % (name, tier,
                     " ".join("ce_%s=%.3f" % (h, r["ce"][h]) for h in HEADS),
                     time.time() - t0), flush=True)
            print("ABL_MIX model=%s tier=%s collapse=%.3f label=%s pred=%s"
                  % (name, tier, r["collapse"], r["label_mode"],
                     r["pred_mode"]), flush=True)
            del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
