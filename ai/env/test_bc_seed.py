"""A fixed --seed must reproduce a BC run; a different seed must not.

Task 3 (#97) of `ai/docs/plan-2026-10-23-observation-rules-card.md`.  Why this is
not a nicety: the paired rule-card A/B ran at the full production budget and the
card-less control scored in-corpus `top1_item_id` 0.496, while the DEPLOYED
checkpoint -- same recipe, same corpus -- scores 0.623 on the same tier.  The
run-to-run variance of one training draw is therefore larger than the effect the
gate was judging, which makes every single-run comparison in this pipeline
uninterpretable.

Calling `manual_seed` is not proof of reproducibility, so this test checks bits
instead of calls.  A `DataLoader(shuffle=True)` draws its permutation from the
`generator` handed to it, not from the global RNG, so a run that "sets all the
seeds" can still feed the batches in a different order and end at different
weights.  The real trainer is run three times as a subprocess (seed S, seed S,
seed S+1) and named tensors from the saved state dicts are compared:

  * CPU (`mode=exact`): the two same-seed runs must be BIT-identical.  This is
    the part the trainer controls -- weight init, the shuffle generator, the
    scenario-dropout draws -- so it is the assertion.
  * CUDA (`mode=near`): the same-seed pair must be at least `--tol` times closer
    to each other than either is to the seed+1 run.  It cannot be bit-exact:
    cuDNN/cuBLAS reduction kernels (conv backward / atomicAdd) are not seedable,
    and forcing `torch.use_deterministic_algorithms(True)` would be a production
    change this task does not make (reported as a concern instead).  A seeding
    regression on the GPU path still trips this because a wrong batch order moves
    the weights by the full seed-to-seed distance, not by kernel noise.

Every checkpoint must also state the seed that made it, so an artifact on disk is
attributable to an arm of a repeat batch.

Budget is 60 steps, not the production 20 epochs (~15 min per arm), because this
has to stay cheap enough to sit in a batch preflight.  Outputs are
`runs/_seed_{a,b,c}.pt` and are deleted on the way out.  `--no-balance` is passed
explicitly: every arm this project actually trains runs that way (inverse-frequency
balancing once collapsed a rare mode into the mask argmax), so a test that silently
used the balancing default would measure a recipe nobody runs.  Offline only -- no
engine, and the read-only corpus is never written.

Usage:
  python env/test_bc_seed.py [--steps 60] [--seed 0] [--device cuda|cpu]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
TRAINER = AI / "env" / "train_commander_bc_v2.py"

# The tensors the plan names.  `heads.item_id.bias` exists in both architectures
# since fix round R1 kept the flat item head, but a checkpoint without it is
# reported as skipped rather than crashing the comparison.
NAMED = ("heads.mode.weight", "heads.item_id.bias")


def _check_interpreter() -> str | None:
    """Refuse to run under anything but the project interpreter.

    `C:\\Python314` has torch and would train this corpus happily, yet the project
    forbids it (it lacks `ra2yrproto`, so every other script in the pipeline
    misreports as an engine fault).  Better to say so here than to certify a
    number measured by an interpreter no batch uses.
    """
    try:
        import ra2yrproto  # noqa: F401
    except Exception as exc:
        return "%s: %s" % (type(exc).__name__, exc)
    return None


def _run_trainer(out: Path, seed: int, args) -> dict | None:
    """One real training run in a fresh interpreter; returns its checkpoint."""
    import torch

    cmd = [sys.executable, str(TRAINER),
           "--data", str(Path(args.data).resolve()),
           "--out", str(out),
           "--no-balance",
           "--max-steps", str(args.steps),
           "--device", args.device,
           "--seed", str(seed)]
    if args.rule_card is not None:
        cmd += ["--rule-card", args.rule_card]
    print("TEST_SEED_RUN %s" % " ".join(cmd[1:]), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(AI))
    if proc.returncode != 0:
        print("TEST_SEED_FAIL trainer rc=%d out=%s" % (proc.returncode, out))
        for ln in [x for x in (proc.stdout or "").splitlines() if x][-4:]:
            print("  stdout| %s" % ln)
        for ln in (proc.stderr or "").strip().splitlines()[-6:]:
            print("  stderr| %s" % ln)
        return None
    if not out.is_file():
        print("TEST_SEED_FAIL no checkpoint written: %s" % out)
        return None
    ckpt = torch.load(out, map_location="cpu", weights_only=True)
    if not args.keep:
        out.unlink()                    # nothing accumulates in runs/
    return ckpt


def _named(ckpt: dict) -> dict:
    state = ckpt.get("model") or {}
    return {name: state[name] for name in NAMED if name in state}


def _gaps(a: dict, b: dict) -> tuple[float, list[str]]:
    """Largest absolute discrepancy per named tensor: 0.0 means bit-identical."""
    worst = 0.0
    problems = []
    if sorted(a) != sorted(b):
        return float("inf"), ["named-tensor-set-changed(%s!=%s)"
                              % (sorted(a), sorted(b))]
    for name in a:
        x, y = a[name], b[name]
        if tuple(x.shape) != tuple(y.shape) or x.dtype != y.dtype:
            problems.append("%s:shape-or-dtype" % name)
            worst = float("inf")
            continue
        gap = float((x.float() - y.float()).abs().max()) if x.numel() else 0.0
        problems.append("%s=%.3e" % (name, gap))
        worst = max(worst, gap)
    return worst, problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(AI / "runs" / "commander_bc3c.npz"))
    ap.add_argument("--steps", type=int, default=60,
                    help="optimiser steps per run; the production 20 epochs "
                         "would make this preflight cost 15 min per arm")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tol", type=float, default=0.05,
                    help="CUDA mode: same-seed gap must stay under this "
                         "fraction of the seed-to-seed gap")
    ap.add_argument("--rule-card", default=None,
                    help="passed through to the trainer; the default keeps the "
                         "trainer's own default (the deployed recipe)")
    ap.add_argument("--keep", action="store_true",
                    help="leave the three checkpoints on disk for inspection")
    args = ap.parse_args()

    bad = _check_interpreter()
    if bad:
        print("TEST_SEED_FAIL interpreter=%s lacks ra2yrproto (%s)"
              % (sys.executable, bad))
        print("TEST_SEED same=0 diff=0 ok=0")
        return 1

    if args.device is None:
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    exact = args.device != "cuda"
    mode = "exact" if exact else "near%.2g" % args.tol

    outs = [AI / "runs" / name for name in ("_seed_a.pt", "_seed_b.pt",
                                            "_seed_c.pt")]
    seeds = (args.seed, args.seed, args.seed + 1)
    keep = args.keep
    checks: dict[str, bool] = {}
    detail: list[str] = ["device=%s mode=%s steps=%d" % (args.device, mode,
                                                          args.steps)]
    try:
        ck = []
        for out, seed in zip(outs, seeds):
            loaded = _run_trainer(out, seed, args)
            if loaded is None:
                return 1
            ck.append(loaded)

        # A checkpoint must state which seed made it, or the artifact cannot be
        # attributed to an arm of a repeat batch.
        for name, c, seed in zip("abc", ck, seeds):
            got = c.get("seed")
            key = "seed=%s" % name
            if got is None:
                checks[key] = False
                detail.append("%s:missing-from-checkpoint" % key)
            elif int(got) != int(seed):
                checks[key] = False
                detail.append("%s:states-%s-ran-%s" % (key, got, seed))
            else:
                checks[key] = True
                detail.append("%s:states-%s" % (key, got))

        named = [_named(c) for c in ck]
        for n in NAMED:
            if not any(n in d for d in named):
                detail.append("skip=%s(absent-from-model)" % n)
        if not any(named):
            print("TEST_SEED_FAIL no named tensor in any checkpoint: %s"
                  % (NAMED,))
            return 1

        gap_same, det_same = _gaps(named[0], named[1])
        gap_seed, det_seed = _gaps(named[0], named[2])
        detail.append("same-seed(%s)" % ",".join(det_same))
        detail.append("seed%d-vs-seed%d(%s)" % (seeds[0], seeds[2],
                                                ",".join(det_seed)))
        checks["diff"] = gap_seed > 0.0
        if not checks["diff"]:
            detail.append("THE-SEED-CHANGES-NOTHING")
        if exact:
            checks["same"] = gap_same == 0.0
        else:
            checks["same"] = (gap_seed > 0.0
                              and gap_same <= args.tol * gap_seed)
            if gap_same > 0.0:
                detail.append(
                    "cuda-not-bit-exact gap=%.3e vs seed-gap=%.3e ratio=%.2e "
                    "(kernel nondeterminism, not a seedable RNG -- see "
                    "task-3-report)" % (gap_same, gap_seed,
                                        gap_same / max(gap_seed, 1e-30)))
        # The step-by-step loss curve is free evidence that the batch ORDER was
        # the same and not just that two draws happened to land alike.
        curves = [c.get("loss_curve") for c in ck]
        if all(curves):
            checks["curve"] = (list(curves[0]) == list(curves[1])) == exact
            if not exact:
                # On the GPU the curve cannot match either; what matters is that
                # its spread stays inside the same tolerance as the weights.
                dmax = max(abs(float(x) - float(y))
                           for x, y in zip(curves[0], curves[1]))
                dseed = max(abs(float(x) - float(y))
                            for x, y in zip(curves[0], curves[2]))
                checks["curve"] = dmax <= args.tol * max(dseed, 1e-12)
                detail.append("loss-curve same=%.3e seed=%.3e -> %s"
                              % (dmax, dseed, checks["curve"]))
            else:
                detail.append("loss-curve-identical")
        else:
            detail.append("skip=loss-curve(absent-from-checkpoint)")
    finally:
        if not keep:
            for out in outs:
                try:
                    out.unlink()
                except OSError:
                    pass

    checks["ok"] = all(checks.values())
    for d in detail:
        print("TEST_SEED_DETAIL %s" % d)
    print("TEST_SEED same=%d diff=%d ok=%d"
          % (int(checks.get("same", 0)), int(checks.get("diff", 0)),
             int(checks.get("ok", 0))), flush=True)
    if not checks["ok"]:
        print("TEST_SEED_FAIL mode=%s failed=%s"
              % (mode, {k: v for k, v in checks.items() if not v}))
        return 1
    print("TEST_SEED_OK mode=%s device=%s steps=%d seeds=%s"
          % (mode, args.device, args.steps, list(seeds)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
