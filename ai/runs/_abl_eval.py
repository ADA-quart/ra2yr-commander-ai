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
one `[lab/dist/legLab(legAll)]` field: `lab` = rows carrying a label, `dist` =
distinct values among those labels, `legLab` = mean legal columns over *the
labelled rows* (the grid TOP5 is actually ranked against) and `legAll` = the
same mean over all N rows of the set -- the number the first version of this
tool printed, so it stays comparable with the corpus audit (both leg fields
are int-floored, as there).  Two markers follow the fields:
`DEGENERATE=head:distN` for every head with `dist <= 1` (dist 1 = one label
value, so a `top5=1.000` beside a `top1=0.000` is coverage collapse, not
ranking; dist 0 = this set has no labels for that head, and with no labelled
rows to measure both leg fields carry the whole-set width), and
`SUBSET_DIFF=head(covN!=scoredM)` for every head whose labelled count differs
from the count of rows TOP1/TOP5 actually divided by (a label sitting outside
its own mask).  Without the latter, a dense-label corpus would print
`target_cell=145/1/...` while the scores came from 0 rows, i.e. exactly the
ambiguity this line exists to remove.  Only the wide heads (>= 256 columns,
where TOP1 is meaningless at a few hundred labels) get a masked TOP5.
`target_cell` is measured on the coarse 64x64 (4096-column) grid because that
is the grid `CommanderBCDatasetV2` trains on, so its `leg` is not the fine-grid
number quoted in the corpus audit.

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
from env.commander_policy_v2 import build_policy, load_model_state  # noqa: E402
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
    # numpy outside the loop: head -> (labelled, distinct, mean legal columns
    # over the labelled rows, mean legal columns over all N rows).  `labelled`
    # counts rows with label >= 0, while top-1/top-5 divide by `legal[name]`
    # above -- rows that are *also* inside their own mask.  The two subsets are
    # the same only while no label falls outside its mask; that invariant is no
    # longer just a comment, main() reads "scored" below and prints SUBSET_DIFF
    # for every head where the two counts disagree.  A head with no labelled
    # rows has no subset to measure, so legLab falls back to legAll there (the
    # printed lab=0/dist=0 is what carries the meaning).  Both leg fields are
    # int()-floored, the convention the first version of this line used, so the
    # parenthetical stays comparable with the baselines already on record.
    cov = {}
    for name in HEADS:
        vals = np.asarray(ds.labels[name])
        has_lab = vals >= 0
        labelled = vals[has_lab]
        cols = np.asarray(ds.masks[name])
        leg_all = float(cols.sum(1).mean())
        leg_lab = (float(cols[has_lab].sum(1).mean()) if labelled.size
                   else leg_all)
        cov[name] = (int(labelled.size), int(np.unique(labelled).size),
                     int(leg_lab), int(leg_all))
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
        # Rows TOP1/TOP5 were divided by, kept separate from cov's `labelled`
        # so main() can print SUBSET_DIFF instead of trusting a comment.
        "scored": {n: int(legal[n]) for n in HEADS},
        # Pre-existing key, the name is about the *mode* head only: ABL_EVAL's
        # n= field.  Coverage's labelled-row counts are cov[][0], per head.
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
            model = build_policy(ckpt, global_dim=int(ds[0][3].numel())
                                 ).to(args.device)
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
            scored = r["scored"]
            degen = ",".join("%s:dist%d" % (h, cov[h][1])
                             for h in HEADS if cov[h][1] <= 1)
            drift = ",".join("%s(cov%d/scored%d)" % (h, cov[h][0], scored[h])
                             for h in HEADS if cov[h][0] != scored[h])
            print("ABL_EVAL model=%s tier=%s n=%d %s %s"
                  % (name, tier, r["labelled"],
                     " ".join("top1_%s=%.3f" % (h, r["top1"][h])
                              for h in HEADS),
                     " ".join("top5_%s=%.3f" % (h, r["top5"][h])
                              for h in HEADS if h in r["top5"])), flush=True)
            print("ABL_COV model=%s tier=%s [lab/dist/legLab(legAll)] %s%s%s"
                  % (name, tier,
                     " ".join("%s=%d/%d/leg%d(all%d)"
                              % (h, cov[h][0], cov[h][1], cov[h][2], cov[h][3])
                              for h in HEADS),
                     " DEGENERATE=" + degen if degen else "",
                     " SUBSET_DIFF=" + drift if drift else ""), flush=True)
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
