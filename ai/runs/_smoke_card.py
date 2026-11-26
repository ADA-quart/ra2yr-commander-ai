"""Paired rule-card smoke: 200 BC steps with the card against a card-less arm.

`train_commander_bc_v2.py` only prints *train* epoch losses, and 200 steps is
less than one epoch of bc3c, so the epoch line cannot even show whether the run
went down.  This driver calls the real trainer and the real scorer
(`runs/_abl_eval.py`) in-process with a fixed seed per arm, so both arms see the
same data order, and then it applies the plan's gate:

  * smoke:      loss tail < loss head, in-corpus top1_mode >= 0.5
  * card gate (RE-REGISTERED 2026-10-23 by the controller): the 200-step
    absolute bar (pred PRODUCE >= 0.18) was unreachable at ANY architecture
    (both arms collapse to one class at that budget), so the gate is now the
    paired delta vs the control arm: carded pred PRODUCE >= card-less + 0.05
    and carded in-corpus item top-1 >= card-less - 0.02.  The substance is
    unchanged: the card must measurably raise PRODUCE prediction and must not
    degrade in-corpus item accuracy.  Official measurement runs at the P5
    training budget (20 epochs, --no-balance), not at the smoke budget.

The card-less arm is the control: without it the card's own numbers say nothing,
because a 200-step run is far from convergence.  Nothing here touches the
read-only corpus and nothing launches the engine.

Usage:
  python runs/_smoke_card.py --steps 200 --repeats 3
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import io
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.train_commander_bc_v2 import main as train_main  # noqa: E402


def _load_abl_eval():
    spec = importlib.util.spec_from_file_location(
        "abl_eval_for_smoke", AI / "runs" / "_abl_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LOSS_RE = re.compile(
    r"COMMANDER_V2_BC_LOSS window=(\d+) head=([-\d.]+) tail=([-\d.]+)")
TOP1_RE = re.compile(r"ABL_EVAL model=\S+ tier=\S+ n=\d+ "
                     r"[^\n]*?top1_mode=([\d.]+)[^\n]*?top1_item_id=([\d.]+)")
MIX_RE = re.compile(r"ABL_MIX model=\S+ tier=\S+ collapse=[\d.]+ "
                    r"label=(\{[^\n]*?\}) pred=(\{[^\n]*?\})\s*$")


def _produce_share(text: str) -> float:
    """pred PRODUCE share; a mode the argmax never picks prints no key at all.

    That absence is the collapse the gate is measuring, so it reads as 0.000
    rather than as a missing number.
    """
    m = MIX_RE.search(text)
    if m is None:
        raise SystemExit("no ABL_MIX line:\n%s" % text[-2000:])
    pred = ast.literal_eval(m.group(2))
    return float(pred.get("PRODUCE", 0.0))


def _call(fn, argv: list[str]) -> str:
    """Run a script's main() with argv patched, returning its stdout."""
    old = list(sys.argv)
    buf = io.StringIO()
    sys.argv = [str(argv[0])] + [str(v) for v in argv[1:]]
    try:
        with contextlib.redirect_stdout(buf):
            code = fn()
    finally:
        sys.argv = old
    text = buf.getvalue()
    if code not in (0, None):
        raise SystemExit("sub-run %s exited %s\n%s" % (argv[1], code, text))
    return text


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_arm(arm: str, card_arg: str, out: Path, args, abl) -> dict:
    _seed_everything(args.seed)
    text = _call(train_main, [
        "train_commander_bc_v2.py", "--data", args.data, "--out", str(out),
        "--no-balance", "--epochs", str(args.epochs),
        "--max-steps", str(args.steps), "--batch-size", str(args.batch_size),
        "--device", args.device, "--rule-card", card_arg])
    loss = LOSS_RE.search(text)
    if loss is None:
        raise SystemExit("no loss line for arm=%s:\n%s" % (arm, text[-2000:]))
    head, tail = float(loss.group(2)), float(loss.group(3))
    _seed_everything(args.seed)
    ev = _call(abl.main, [
        "_abl_eval.py", "--model", "%s=%s" % (arm, out),
        "--val", "in-corpus=%s" % args.val,
        "--batch-size", str(args.eval_batch_size), "--device", args.device])
    top1 = TOP1_RE.search(ev)
    if top1 is None:
        raise SystemExit("scoring lines missing for arm=%s:\n%s"
                         % (arm, ev[-2000:]))
    return {"arm": arm, "loss0": head, "loss1": tail,
            "top1_mode": float(top1.group(1)),
            "item_top1": float(top1.group(2)),
            "produce": _produce_share(ev),
            "eval": ev, "train": text}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(AI / "runs" / "commander_bc3c.npz"))
    ap.add_argument("--val", default=str(AI / "runs" / "commander_bc3c.npz"),
                    help="in-corpus tier; defaults to the training corpus")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3,
                    help="the trainer has no --seed yet (Task 3), so the arms "
                         "are not perfectly paired; repeats + a per-arm mean "
                         "is what makes the gate number mean something")
    ap.add_argument("--produce-delta", type=float, default=0.05,
                    help="re-registered gate: carded pred PRODUCE must exceed "
                         "the card-less control by at least this much")
    ap.add_argument("--item-slack", type=float, default=0.02,
                    help="re-registered gate: how far the carded in-corpus "
                         "item top-1 may fall below the control")
    ap.add_argument("--mode-min", type=float, default=0.5)
    args = ap.parse_args()

    abl = _load_abl_eval()
    arms = (("card", str(AI / "runs" / "type_features.npz")), ("nocard", "none"))
    rows: list[dict] = []
    problems: list[str] = []
    for rep in range(args.repeats):
        seed = args.seed + rep
        for arm, card_arg in arms:
            # rep 0 keeps the plan's exact file names; extra repeats are
            # suffixed so nothing overwrites the arm the gate is read from.
            tag = "" if rep == 0 else "_s%d" % seed
            out = AI / "runs" / ("_smoke_%s%s.pt" % (arm, tag))
            r = run_arm(arm, card_arg, out, args, abl)
            rows.append(r)
            print("SMOKE_CARD arm=%s seed=%d loss0=%.4f loss1=%.4f "
                  "top1_mode=%.3f item_top1=%.3f produce_pred=%.3f"
                  % (arm, seed, r["loss0"], r["loss1"], r["top1_mode"],
                     r["item_top1"], r["produce"]), flush=True)
            if not r["loss1"] < r["loss0"]:
                problems.append("%s seed=%d loss did not fall (%.4f -> %.4f)"
                                % (arm, seed, r["loss0"], r["loss1"]))
            if r["top1_mode"] < args.mode_min:
                problems.append("%s seed=%d top1_mode=%.3f < %.3f"
                                % (arm, seed, r["top1_mode"], args.mode_min))
    means = {}
    for arm, _ in arms:
        sel = [r for r in rows if r["arm"] == arm]
        means[arm] = {k: float(np.mean([r[k] for r in sel]))
                      for k in ("loss0", "loss1", "top1_mode", "item_top1",
                                "produce")}
        print("SMOKE_MEAN arm=%s loss0=%.4f loss1=%.4f top1_mode=%.3f "
              "item_top1=%.3f produce_pred=%.3f repeats=%d"
              % (arm, means[arm]["loss0"], means[arm]["loss1"],
                 means[arm]["top1_mode"], means[arm]["item_top1"],
                 means[arm]["produce"], len(sel)), flush=True)
    delta = means["card"]["produce"] - means["nocard"]["produce"]
    print("SMOKE_VS produce_card=%.3f produce_nocard=%.3f delta=%+.3f "
          "item_card=%.3f item_nocard=%.3f delta=%+.3f"
          % (means["card"]["produce"], means["nocard"]["produce"], delta,
             means["card"]["item_top1"], means["nocard"]["item_top1"],
             means["card"]["item_top1"] - means["nocard"]["item_top1"]),
          flush=True)
    card = means["card"]
    if card["produce"] - means["nocard"]["produce"] < args.produce_delta:
        problems.append("GATE produce delta=%.3f < +%.3f (card=%.3f nocard=%.3f)"
                        % (card["produce"] - means["nocard"]["produce"],
                           args.produce_delta, card["produce"],
                           means["nocard"]["produce"]))
    if card["item_top1"] - means["nocard"]["item_top1"] < -args.item_slack:
        problems.append("GATE item delta=%.3f < -%.3f (card=%.3f nocard=%.3f)"
                        % (card["item_top1"] - means["nocard"]["item_top1"],
                           args.item_slack, card["item_top1"],
                           means["nocard"]["item_top1"]))
    if problems:
        for p in problems:
            print("SMOKE_CARD_FAIL %s" % p)
        print("SMOKE_CARD_NOT_OK problems=%d" % len(problems))
        return 1
    print("SMOKE_CARD_OK repeats=%d gate produce-delta>=%.3f item-delta>=-%.3f"
          % (args.repeats, args.produce_delta, args.item_slack))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
