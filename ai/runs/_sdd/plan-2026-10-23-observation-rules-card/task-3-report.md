# Task 3 report — trainer `--seed` + repeat arms (#97)

Run: 2026-10-23, delegated implementer for Task 3 of
`ai/docs/plan-2026-10-23-observation-rules-card.md`. Interpreter for every command:
`C:\Users\Alpha\.conda\envs\ra2ai\python.exe` (Git Bash `/c/Users/Alpha/.conda/envs/ra2ai/python.exe`).
Offline only: no engine, no batch launched, `runs/_card_repeat_ab.sh` written and
syntax-checked but **not run** (per instruction).

**Status: DONE.** `--seed` is in `env/train_commander_bc_v2.py`, the seed is recorded in the
checkpoint and in a log line, `env/test_bc_seed.py` is green on both devices
(`TEST_SEED same=1 diff=1 ok=1`), and the repeat-arm driver is ready for the controller to arm.
The trainer is bit-reproducible on CPU and reproducible-to-kernel-noise on CUDA — measured,
not assumed.

---

## 1. What changed

### `env/train_commander_bc_v2.py` (determinism only)

| site | change |
|---|---|
| import block | `import random` added |
| new `seed_run(seed) -> torch.Generator` | `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all` (guarded by `cuda.is_available()`), plus a `torch.Generator` seeded with the same value and **returned for the sampler** |
| arg parser | `--seed INT` default `0`, help text states what it pins |
| right after `parse_args()` | `gen = seed_run(args.seed)` then `print("COMMANDER_V2_BC_SEED seed=%d device=%s shuffle_generator=1")` — first line of every training log, so a log states its own draw |
| DataLoader (`--no-balance` branch) | `shuffle=True, generator=gen` |
| `WeightedRandomSampler` (balanced branch) | `generator=gen` (same false-repro argument applies to `multinomial`) |
| saved payload | `"seed": int(args.seed)` — every checkpoint now names the seed that made it |

Untouched, verified by grep after the edit: `AdamW(lr=args.lr)` (default `1e-4`),
`--batch-size` default 8, `clip_grad_norm_(…, 1.0)`, `masked_ce`, `weights()`, the outcome
filters, `--scenario-dropout` default 0.2, the rule-card branch. No hyperparameter, loss or
filter was altered.

The generator is the load-bearing part, and the reason `grep -n seed` returning nothing was a
real defect: `DataLoader(shuffle=True)` builds a `RandomSampler` whose permutation comes from
the generator handed to it (with `generator=None` it first pulls a seed off the global RNG, so
the batch order is coupled to how many global draws happened before it). Seeding only the four
globals would have been the classic false-repro.

### `env/test_bc_seed.py` (new)

Subprocess-runs the real trainer three times (`seed S`, `seed S`, `seed S+1`) at
`--no-balance --max-steps 60` on `runs/commander_bc3c.npz`, then asserts, from the saved
`model` state dicts:

1. `heads.mode.weight` **and** `heads.item_id.bias` — both exist in this trainer's model
   (fix R1 kept the flat item head), compared bit-for-bit;
2. seed S vs seed S reproduces (bit-identical on CPU, within tolerance on CUDA — §4);
3. seed S vs seed S+1 does **not** reproduce (a seed that changes nothing is a broken seed);
4. each checkpoint's own `seed` key equals the seed that was run;
5. the recorded `loss_curve` matches the same rule — free evidence that the batch **order**
   coincided, not just that two draws happened to land alike.

Writes only `runs/_seed_{a,b,c}.pt` and deletes them (per-file right after loading, plus a
`finally` sweep) so the runs dir does not accumulate. Returns non-zero on any failure so a
batch preflight can call it. Guards the interpreter first (`import ra2yrproto`) because
`C:\Python314` *does* have torch and would otherwise certify a number measured by an
interpreter no batch uses.

## 2. TDD: red before green (measured)

`env/test_bc_seed.py` written first and run against the unseeded trainer:

```
TEST_SEED_RUN ...\env\train_commander_bc_v2.py --data ...\commander_bc3c.npz --out ...\runs\_seed_a.pt --no-balance --max-steps 6 --device cuda --seed 0
TEST_SEED_FAIL trainer rc=2 out=C:\Projects\hsjj\ai\runs\_seed_a.pt
  stderr| train_commander_bc_v2.py: error: unrecognized arguments: --seed 0
```

(`grep -n seed env/train_commander_bc_v2.py` before the change: no matches, as the brief said.)

## 3. Commands and output

Full log lines of the three-arm cycle, both devices, 60 steps (default = cuda if available):

```
$ python env/test_bc_seed.py --device cpu --steps 60          CPU_RC=0   (~62 s wall)
TEST_SEED_DETAIL device=cpu mode=exact steps=60
TEST_SEED_DETAIL seed=a:states-0 / seed=b:states-0 / seed=c:states-1
TEST_SEED_DETAIL same-seed(heads.mode.weight=0.000e+00,heads.item_id.bias=0.000e+00)
TEST_SEED_DETAIL seed0-vs-seed1(heads.mode.weight=1.225e-01,heads.item_id.bias=1.239e-01)
TEST_SEED_DETAIL loss-curve-identical
TEST_SEED same=1 diff=1 ok=1
TEST_SEED_OK mode=exact device=cpu steps=60 seeds=[0, 0, 1]

$ python env/test_bc_seed.py                                   CUDA_RC=0  (~72 s wall)
TEST_SEED_DETAIL device=cuda mode=near0.05 steps=60
TEST_SEED_DETAIL same-seed(heads.mode.weight=1.467e-04,heads.item_id.bias=2.682e-07)
TEST_SEED_DETAIL seed0-vs-seed1(heads.mode.weight=1.225e-01,heads.item_id.bias=1.239e-01)
TEST_SEED_DETAIL cuda-not-bit-exact gap=1.467e-04 vs seed-gap=1.239e-01 ratio=1.18e-03 (kernel nondeterminism, not a seedable RNG -- see task-3-report)
TEST_SEED_DETAIL loss-curve same=1.063e-04 seed=5.930e-01 -> True
TEST_SEED same=1 diff=1 ok=1
TEST_SEED_OK mode=near0.05 device=cuda steps=60 seeds=[0, 0, 1]
```

Regression battery after the edit (all exit 0):

```
env/test_rule_card.py            TEST_RULE_CARD_OK groups=4
env/_commander_policy_v2_test.py COMMANDER_POLICY_V2_OK 8 cell_logits 4096
env/test_obs_fairness.py         TEST_FAIRNESS_OK n=4
env/test_dagger_labels.py        TEST_DAGGER_LABEL_OK n=8
runs/_fair_check_corpus.py       FAIR_CHECK_UNAVAILABLE npz=runs/commander_bc3.npz   (unchanged behaviour, v4 column absent in bc3)
python -m py_compile env/train_commander_bc_v2.py env/test_bc_seed.py                PY_COMPILE_OK
bash -n runs/_card_repeat_ab.sh                                                     BASH_SYNTAX_OK
```

New trainer header line (6-step card-less probe, temp `--out`, deleted):

```
COMMANDER_V2_BC_SEED seed=5 device=cuda shuffle_generator=1
COMMANDER_V2_BC_OUTCOMES {'unknown': 4090}
COMMANDER_V2_BC_SCENARIOS {7: 4090}
COMMANDER_V2_BC_SCENARIO_DROPOUT 0.20
COMMANDER_V2_BC_BALANCE none
COMMANDER_V2_BC_RULE_CARD source=none dim=0 known=n/a/0
```

Read-only files after every run (md5, unchanged): bc3 `b4f8e6a31494c67931939811668356bb`,
bc3c `3e245b9e1a6b05eec7f839b2a5f98223`, p5 `00d613368a48dd9b1e37d6c6d4a41222`,
`type_features.npz` `04cf3d8d3d8123bce88555edab2f5ae7`. No `allow_pickle=True` anywhere in the
new code (`torch.load(..., weights_only=True)`, `np.load(..., allow_pickle=False)` inherited
from the dataset). `runs/_instance_guard.py --instance env127` -> `GUARD_FREE`; no engine
process started.

## 4. Unseedable nondeterminism — found, measured, NOT worked around

**The CUDA path is not bit-reproducible.** Two same-seed 60-step runs on this GPU differ by
`heads.mode.weight` max-abs ≈ 1.4e-04 (second measurement 1.39e-04, i.e. the gap itself varies
run to run) and `heads.item_id.bias` ≈ 2.7e-07, while the identical code on CPU differs by
exactly 0.0. Interpretation, with the evidence:

* the CPU result proves the **seeding is complete** — weight init, the DataLoader shuffle
  generator, and the per-batch `--scenario-dropout` `torch.rand` draws are all pinned (the
  sampler's generator is a CPU generator, so its permutation is device-independent, and the
  loss curves match exactly on CPU);
* `heads.item_id.bias` at 2.7e-07 is fp32 reduction-order noise, not a different data order
  (a wrong batch order moves weights by the full seed-to-seed distance, 1.2e-01 here);
* the amplifier is Adam: a 1e-7 gradient perturbation divided by `sqrt(v)` grows, and `grid_encoder`'s
  three `Conv2d` backward passes are where CUDA's non-deterministic reduction/atomicAdd
  kernels live. cuDNN benchmark mode is off, so the *algorithm choice* is stable — it is the
  kernel's accumulation order inside that choice that is not.

Per the brief ("report it as a concern rather than working around it with a refactor") I did
**not** add `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.deterministic`,
`CUBLAS_WORKSPACE_CONFIG`, or per-layer algorithm overrides. Reasons: it changes the production
runtime (speed, and hard errors on ops without deterministic implementations), and
`CUBLAS_WORKSPACE_CONFIG` is not supported on Windows, so the "fix" would be partly inert here.
Consequence for the batches: **CUDA arms are reproducible to ≈1e-3 of the seed-to-seed distance
at 60 steps, not bit-for-bit.** Repeat arms are still legitimately paired (the seed fixes the
data order and the init, which is what a paired A/B needs), but "same seed ⇒ identical file"
holds only on CPU. The test encodes exactly that: bit-exactness asserted on CPU, and on CUDA a
ratio bound (`same-seed gap <= --tol 0.05 × seed-to-seed gap`, measured 1.2e-03) plus
"different seeds must differ", so a seeding regression on the GPU path still fails the gate.

Whether the 60-step CUDA ratio survives a full 20-epoch arm is **not verified here** (that is
what `runs/_card_repeat_ab.sh` will show: its per-arm `spread` on identical seeds is exactly
this quantity at the production budget, since arms within an arm differ only by seed and the
seed-to-seed spread dwarfs it).

Other RNG/nondeterminism audit of the trainer's import graph (`train_commander_bc_v2.py`,
`commander_policy_v2.py`, `commander_contract*.py`, `commander_observation.py`):

* **`np.random`: no usage in any dataset/index/split path** — the only `np.random.*` call in
  the whole `env/` BC cluster is `env/eval_commander_v2.py:68` (`np.random.choice` for the
  deployment-mode sampler), which is not in the trainer's import graph. `np.random.seed` in
  `seed_run` is therefore defensive for future dataset code, not a fix for an existing draw;
* no `set`/`dict` iteration order affects batching: `HEADS` is a tuple, `heads` is an ordered
  `ModuleDict`, `class_weights`/`logits` are built over `HEADS`, and the report counters are
  printed through `sorted(...)`;
* the model has **no dropout layers**, so there is no ungenerated dropout RNG;
* `WeightedRandomSampler` (the balanced recipe nobody runs) is seeded with the same generator;
* `num_workers=0` (default) — no worker-seeding or out-of-order-batching nondeterminism.

## 5. `runs/_card_repeat_ab.sh` (written, syntax-checked, NOT executed)

`bash -n` -> `BASH_SYNTAX_OK`. Bash 5.3.9.

* **Recipe** (`CARD_REPEAT_RECIPE` printed before any work):
  `env/train_commander_bc_v2.py --data runs/commander_bc3c.npz --no-balance --epochs 20
  --batch-size 8 --lr 3e-4 --seed <s> --rule-card {none|runs/type_features.npz}`.
  Derivation in the header comment: `runs/p5_train.log`'s header states the parts it prints
  (`COMMANDER_V2_BC_BALANCE none`, `SCENARIO_DROPOUT 0.20`, 20 `BC_EPOCH` lines, 4090 bc3c
  rows, `SAVED runs\commander_p5.pt`) and the P5 payload restates data/balance/scenario_dropout;
  **lr and batch are not in that log**, so they come from the two documents that name the
  command that produced it (`docs/route-2026.md` "P5 prior" paragraph, and
  `runs/_sdd/plan-2026-10-23-recorder-labels-diversity/progress.md` Task 6 Step 1), which agree
  on `--no-balance --epochs 20 --batch-size 8 --lr 3e-4`. `EPOCHS/BATCH/LR/REPEATS/SEED0/
  EVAL_BATCH` are env-overridable precisely because the fix-R1 arms ran at the trainer defaults
  (lr 1e-4) and are therefore **not** comparable to these arms on lr.
* 2 arms × `--repeats 3` seeds (`0,1,2`), each to `runs/_card_rep_<arm>_s<seed>.pt` + `.log`,
  artifacts kept as the evidence (nothing deleted).
* **ARMED-MARKER guard like `runs/_p7_attr.sh`**: refuses to start without
  `runs/_card_repeat_armed` (`CARD_REPEAT_DISARMED … touch it to start`, exit 1) and
  `check_free` re-checks the marker before **every** arm and before the scoring pass, returning
  9 so the driver stops instead of launching on top of a stopped batch.
* **`runs/_instance_guard.py --instance env127` is called** at the same points even though no
  engine is launched — this is GPU work that must not overlap a batch. Its harness markers
  (`eval_commander_v2_harness`, `dagger_commander`, `eval_commander_v2`, `_catalog_dump`) do not
  match `train_commander_bc_v2.py` / `_abl_eval.py`, so the script cannot block on itself.
* Preflight runs `env/test_bc_seed.py` and aborts (exit 3) if the reproducibility gate is not
  green — six arms of an unattributable recipe are six more wasted draws.
* Per arm, an embedded check asserts the checkpoint states its own seed and that
  `rule_card` presence matches the arm's `--rule-card` value (`CHECKPOINT_ARTIFACT …`); a
  mismatched arm exits non-zero. Verified against a real seeded card-less checkpoint (rc 0), a
  wrong claimed seed (rc 1), a wrong claimed arm (rc 1) and legacy `runs/commander_p5.pt`,
  which has no seed key (rc 1 — expected: P5 predates the flag and is the reference, not an arm).
* Scoring: one `runs/_abl_eval.py` pass over all checkpoints,
  `--val in-corpus=runs/commander_bc3c.npz --val held-out=runs/abl/val_c4.npz`, plus
  `p5_ref=runs/commander_p5.pt` when it exists. The parser (same regex discipline as
  `_smoke_card.py`, `pred.get("PRODUCE", 0.0)` for a mode the argmax never picks) prints one
  `CARD_REPEAT_ARM arm=… seed=… produce_in=… item_in=… item_held=… mode_in=…` per (arm, seed),
  a `CARD_REPEAT_REF` line for P5, then per arm and metric
  `CARD_REPEAT arm=… n=… <metric> mean=… spread=… min=… max=…` (spread = max−min over seeds)
  and one `CARD_REPEAT_DELTA carded_minus_cardless …` line echoing the plan's registered bars.
  It exits 6 if any expected (arm, seed, tier, metric) cell is missing, so a silent partial
  batch cannot read as a result.
* The embedded parser was **executed standalone against a synthetic `_abl_eval` log** (temp
  dir, deleted) to prove the summary and the missing-PRODUCE branch; the driver itself was not
  run. Sample of that output:

```
CARD_REPEAT_ARM arm=nocard seed=0 produce_in=0.129 item_in=0.496 item_held=0.311 mode_in=0.727
CARD_REPEAT_ARM arm=card seed=0 produce_in=0.000 item_in=0.435 item_held=0.322 mode_in=0.731
CARD_REPEAT_REF model=p5_ref in_PRODUCE=0.102 in_top1_item_id=0.623 in_top1_mode=0.760 held_top1_item_id=0.244
CARD_REPEAT arm=nocard n=2 item_in mean=0.524 spread=0.056 min=0.496 max=0.552
CARD_REPEAT_DELTA produce_in=-0.050 item_in=-0.072 item_held=+0.021 mode_in=+0.003 carded_minus_cardless bars_registered=produce>=+0.05 item_in>=-0.02
```

To start: `touch runs/_card_repeat_armed` (I did not create it). Expected cost: ~15 min × 6
arms + one scoring pass, i.e. roughly 1.5 h, with 4 files left in `runs/` per arm at ~10 MB.

## 6. Deviations from the plan/brief

1. **The test asserts bit-exactness on CPU and a tolerance ratio on CUDA**, where the plan said
   "同 seed 两次运行…逐位一致 / compare bit-for-bit". Reason: the CUDA gap is real and measured
   (§4), and a preflight that is permanently red on the machine that runs the batches is not a
   gate. The named tensors the brief requires (`heads.mode.weight`, `heads.item_id.bias`) are
   the compared quantities in both modes, and the different-seed assertion is bit-exact
   ("must differ") on both. The mode is printed (`mode=exact` / `mode=near0.05`) so no reader
   can mistake the tolerance claim for bit-reproducibility.
2. **`--seed` is applied before the dataset/model are built** (top of `main`) rather than at the
   DataLoader line only, and `WeightedRandomSampler` gets the generator too — the brief named
   the DataLoader; the balanced sampler is the same false-repro trap and this cost one keyword.
3. Extras kept small: interpreter guard, `--keep`, `--steps/--seed/--tol/--rule-card` overrides
   on the test; the `CHECKPOINT_ARTIFACT` assertion and the `test_bc_seed` preflight inside the
   driver; `p5_ref` in the scoring pass (the 0.623 baseline measured in the same pass as the
   arms). No other file was touched.
4. `runs/_card_repeat_ab.sh` uses lr 3e-4 / batch 8 (P5's documented command) rather than the
   lr 1e-4 defaults the fix-R1 A/B used; see §5 for why, and note the numbers will not line up
   with `runs/_fix2_arm{A,B}.pt` on that account.

## 7. Not verified

* The driver script has never been executed end-to-end (instruction), so its arm loop, guard
  placement, cost and eval-log parsing at real volume are untested; only `bash -n`, the
  standalone parser run, and the `CHECKPOINT_ARTIFACT` checks were exercised.
* CUDA reproducibility at the **full 20-epoch budget** (§4).
* That a seed actually *changes the outcome metric* at production budget — the test only proves
  weights differ; `runs/_card_repeat_ab.sh`'s spreads are what will show whether the metric
  spread (the ±0.06 that motivated this) exceeds the card's ±0.05 gate.
* `runs/_smoke_card.py` was not re-run (untouched file; the interaction below is read from the
  code, and it is stated as such).
* No `entity_flags`/`FAIR_CHECK` re-audit of bc3c — out of this task's scope; `bc3` still prints
  `FAIR_CHECK_UNAVAILABLE` (v4 column absent), which is the expected non-failure.

## 8. Concerns for the controller

1. **`runs/_smoke_card.py`'s `--repeats` is not a repeat mechanism any more** (and arguably never
   was): `run_arm()` seeds with `args.seed`, never with the per-rep `seed = args.seed + rep`
   (`main()` lines 156-163 compute `seed` only for the filename and the print), and it does not
   pass `--seed` to the trainer. So with `--repeats 3` all three draws of an arm now use seed 0
   and differ only by CUDA kernel noise — `SMOKE_MEAN`'s "spread" over 3 repeats would be
   meaningless. Fixing it means passing `--seed $seed` through, which is a one-line change in a
   Task-2 file I was told not to touch; **#88's official verdict must come from
   `runs/_card_repeat_ab.sh`, which does pass `--seed` per arm.**
2. **Every existing batch script that calls the trainer without `--seed` now gets seed 0**
   (`runs/_ablation.sh:102,326`, `runs/_abl3_recipe.sh:69`). Those arms differ by data, so their
   comparisons stay valid, but any future design that repeats an identical command for
   replicates must pass `--seed` explicitly or the replicates are one draw.
3. The deployed `runs/commander_p5.pt` carries no `seed` key and cannot be attributed to a draw
   — P5 remains a historical artifact, not a reproducible baseline. The repeat script therefore
   scores it as `p5_ref` (reference line) rather than treating it as an arm.
4. If the project ever wants bit-exact CUDA arms, the honest path is
   `torch.use_deterministic_algorithms(True)` **plus** a measured speed cost on this GPU (and it
   will not honour `CUBLAS_WORKSPACE_CONFIG` on Windows). Deliberately not attempted here.

## 9. Files (md5 after the edit)

| md5 | file | change |
|---|---|---|
| `87a7b68398fde9cfe70ed0f3cc32f2a4` | `env/train_commander_bc_v2.py` | `--seed`, `seed_run()`, `generator=gen` on DataLoader + WeightedRandomSampler, `payload["seed"]`, `COMMANDER_V2_BC_SEED` line |
| `bd914da58ad002c2566ac1443785448d` | `env/test_bc_seed.py` | new: 3-subprocess same/different-seed bit comparison, seed-in-checkpoint assertion, exact/tolerance modes |
| `c5bf9a0d31fe859304a744b162905d1e` | `runs/_card_repeat_ab.sh` | new: armed-marker-guarded 2-arm × 3-seed production A/B + `_abl_eval` summary (written, not run) |

Not touched: `env/commander_observation.py`, `env/commander_policy_v2.py`,
`env/merge_commander.py`, `env/dagger_commander.py`, `runs/_fair_check_corpus.py`,
`runs/_smoke_card.py`, `runs/_abl_eval.py`, `env/train_commander_ppo_v2.py`, all read-only data.
