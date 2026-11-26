# Task 2 report — 规则卡片进策略 (#88)

Implementer run: 2026-10-23, plan `ai/docs/plan-2026-10-23-observation-rules-card.md`, Task 2 only
(Task 3 `--seed` untouched — different worker). Interpreter for every command below:
`C:\Users\Alpha\.conda\envs\ra2ai\python.exe` (shown as `python.exe`).

**Status: DONE_WITH_CONCERNS.** The code is implemented, tested green, and old checkpoints
still evaluate bit-identically; but the plan's Step 6 acceptance bar is **not met** and, per the
instruction, it was not loosened, not "fixed", and no re-collection is proposed.

Step 6 gate numbers (200-step BC smoke, in-corpus tier `runs/commander_bc3c.npz`, masked argmax):

| arm | pred PRODUCE | item_id top-1 | label PRODUCE | gate |
|---|---|---|---|---|
| **with card** | **0.000** | **0.185** | 0.262 | FAIL (needs >= 0.18 / >= 0.62) |
| card-less control (same budget) | 0.000 | 0.230 | 0.262 | n/a (control) |

---

## 1. What was built

The static rule card `runs/type_features.npz` (1024 rows x 29 float32 rule features, 549 rows
`known`) is injected into `CommanderPolicyV2` as buffers:

- entity encoder input: `ENTITY_DIM (10)` -> `ENTITY_DIM + 29`, per-token card row concatenated
  inside `forward()`;
- the `item_id` head is replaced by a card decomposition
  `logits["item_id"] = item_ctx(h) @ rule_card.T + item_bias` (still exactly
  `ACTION_HEADS["item_id"] = 1024` columns);
- the card row index is recovered inside `forward()` from `entities[..., 5]`
  (`_type_index`: `(e*1024).round().long().clamp(0,1023)`), so **`forward()`'s signature never
  changed and no call site had to pass a new argument**;
- a card-less model is byte-for-byte the old architecture (`rule_dim = 0`, flat
  `heads.item_id`, `entity_encoder[0].in_features == 10`), so old checkpoints and the old corpus
  keep evaluating;
- `entity_flags` is never read by the policy — the card path reads `entities[..., 5]` only, and
  `entity_flags` is not a key of the batch dict the model sees. The card is public static game
  data, so the fairness red line is intact.

"No imputation" is enforced, not just promised: `load_rule_card()` raises if any row with
`known == False` carries a non-zero value, and `rule_card_known` is carried as a buffer and as a
checkpoint key instead of the unknown rows being filled with anything.

Production reconstruction is centralised in one helper so every call site stays correct:

```python
def build_policy(ckpt: Mapping[str, object], global_dim: int) -> CommanderPolicyV2:
    card = ckpt.get("rule_card"); known = ckpt.get("rule_card_known")
    return CommanderPolicyV2(global_dim=int(global_dim), rule_card=card, rule_card_known=known)
```

## 2. Files changed (md5 after the edit)

| md5 | file | change |
|---|---|---|
| `3ed10739c4a22daf988dcc6bd4b3fcbd` | `env/commander_policy_v2.py` | `RULE_CARD_DIM/ROWS/DEFAULT`, `load_rule_card()`, `_type_index()`, card buffers, `entity_encoder` in-width, `item_ctx`/`item_bias` decomposition, `build_policy()` |
| `96b0fc36a5d4d9fcb85a5f9067fee055` | `env/train_commander_bc_v2.py` | `--rule-card` (npz path, `none` disables), `--max-steps`, card inheritance from `--init`, `COMMANDER_V2_BC_RULE_CARD` / `_STEP_LIMIT` / `_LOSS` lines, ckpt now stores `rule_card`, `rule_card_known`, `rule_card_dim` (plain int), `rule_card_source`, `max_steps`, `loss_curve` |
| `b9038097cc451309f92a76bc4353f855` | `env/test_rule_card.py` (new) | 4 assertion groups, exit 1 on failure |
| `31a4124f615be2d0f6029a324c6740d1` | `runs/_smoke_card.py` (new) | paired card / card-less 200-step smoke with in-process trainer + `_abl_eval` scorer, per-arm seeding, repeats, hard gate asserts |
| `d9f90e932b60f5caca20fa7a78c0a544` | `env/dagger_commander.py` | call site -> `build_policy` |
| `a9f3d3a01a34083fbcfa306ca1da5621` | `env/eval_commander_v2.py` | call site -> `build_policy` |
| `ec28e7a2ddde1b9f6c9a207332f53fe9` | `env/eval_commander_v2_harness.py` | call site -> `build_policy` |
| `96d7931c12a6ca42a81b9c7e56b885fc` | `env/_bc_parity_check.py` | call site -> `build_policy` |
| `558bdce611dfda6968f73fa04ba7443a` | `env/train_commander_ppo_v2.py` | both model sites -> `build_policy`; `save_checkpoint` writes the card buffers |
| `75f741189724e4711001c4fb65bc5edf` | `runs/_abl_eval.py` | call site -> `build_policy` (scores carded ckpts) |

Not modified: `env/commander_observation.py` (`f3c3aba0e7a9081f7a42bedab37e0a0f`, still Task 1's
version), `masked_logits_v2`, `load_model_state`, `CommanderBCDatasetV2` — the item logits keep
1024 columns, so masking/deployment are untouched.

Outputs written: `runs/_smoke_card.pt`, `runs/_smoke_nocard.pt` (+ `_s1`/`_s2` repeats),
`runs/abl/bc_card20.pt` (beyond-plan diagnostic, see §7).

## 3. TDD sequence (plan step order)

Step 1 (failing test) — first run before any implementation, exactly as the plan requires:

```
$ python.exe env/test_rule_card.py
ImportError: cannot import name 'RULE_CARD_DIM' from 'env.commander_policy_v2'
EXIT=1
```

Test 3 followed the **controller ruling**, not the plan's "20 keys" text (that count was
circular). The card-less arm now asserts non-circular shape parity:

```
heads.item_id.weight.shape == (ACTION_HEADS["item_id"], hidden)   # (1024, 256)
entity_encoder[0].in_features == ENTITY_DIM                        # 10
no state_dict key mentions "rule_card"
load_model_state(fresh, card-less state) -> fresh/unexpected/resized all empty
```

The second of those is the one that actually catches the regression: it is the exact value the
pre-Task-2 model had, and a card leaking into the card-less path would change it.

Final green run (also re-run after the last edit, §5):

```
TEST_RULE_CARD type_index             ok
TEST_RULE_CARD card_in_graph          ok
TEST_RULE_CARD cardless_isomorphism   ok
TEST_RULE_CARD ckpt_roundtrip         ok
TEST_RULE_CARD_OK groups=4
EXIT=0
```

Group 2 (card is live in the graph) is deliberately non-circular: the same `entities` batch is
pushed through a model with a **real-valued synthetic** card and one with an all-zero card; if
the card path were dead the item logits would be equal, so the assert (`max abs diff > 1e-6`)
proves the card is read, not just that a column exists. The plan's cost-200 -> cost-800 swap is
kept as a second probe. Group 2 additionally pins `item_bias.abs().max() == 0` and
`"item_id" not in model.heads`.

Group 4 pins the real checkpoint contract, including one discovered constraint:
`torch.load(..., weights_only=True)` **rejects numpy scalars**, so `rule_card_dim` must be saved
as a plain `int`. Group 4 failed twice before going green — first at the load call, which is the
numpy-scalar trap in the trainer's save path:

```
TEST_RULE_CARD type_index             ok
TEST_RULE_CARD card_in_graph          ok
TEST_RULE_CARD cardless_isomorphism   ok
  File "C:\Projects\hsjj\ai\env\test_rule_card.py", line 201, in group4_ckpt_roundtrip
    got = torch.load(path, map_location="cpu", weights_only=True)
_pickle.UnpicklingError: Weights only load failed. ...
```

then, after that fix, on a card-less checkpoint, because a card-less model never registers the
buffer (this is why the code and tests use `getattr(model, "rule_card", None)` and check
`rule_dim == 0`):

```
  File "C:\Projects\hsjj\ai\env\test_rule_card.py", line 216, in group4_ckpt_roundtrip
    if build_policy(plain, global_dim=16).rule_card is not None:
AttributeError: 'CommanderPolicyV2' object has no attribute 'rule_card'
EXIT=1
```

Both were fixed in the production code (plain-int metadata in the save path; `getattr` for the
absence check), not by weakening the test — real failing-then-green evidence.

Regression battery after the change (all exit 0):

```
env/test_rule_card.py            TEST_RULE_CARD_OK groups=4
env/_commander_policy_v2_test.py COMMANDER_POLICY_V2_OK 8 cell_logits 4096
env/test_obs_fairness.py         FAIR_OBSERVATION_OK visible_objects=2
env/test_dagger_labels.py        TEST_DAGGER_LABEL_OK n=8
runs/_fair_check_corpus.py --npz runs/commander_bc3.npz
                                 FAIR_CHECK_UNAVAILABLE npz=...commander_bc3.npz   (expected: bc3 has no entity_flags column)
```

`python -m py_compile` over all ten touched files: `PY_COMPILE_OK`.

## 4. Step 5/6 measurement (the gate)

`runs/_smoke_card.py --steps 200 --repeats 3` runs each arm in-process with the same seed
(`_seed_everything` per arm), the same data/val (`runs/commander_bc3c.npz`, read-only), the same
budget, then scores both with `runs/_abl_eval.py`'s own functions. Verbatim final line set:

```
SMOKE_CARD arm=card seed=0 loss0=4.3378 loss1=2.9038 top1_mode=0.529 item_top1=0.185 produce_pred=0.000
SMOKE_CARD arm=nocard seed=0 loss0=4.3962 loss1=2.6799 top1_mode=0.529 item_top1=0.234 produce_pred=0.000
SMOKE_CARD arm=card seed=1 loss0=4.3378 loss1=2.9031 top1_mode=0.529 item_top1=0.185 produce_pred=0.000
SMOKE_CARD arm=nocard seed=1 loss0=4.3962 loss1=2.6834 top1_mode=0.529 item_top1=0.228 produce_pred=0.000
SMOKE_CARD arm=card seed=2 loss0=4.3378 loss1=2.9034 top1_mode=0.529 item_top1=0.185 produce_pred=0.000
SMOKE_CARD arm=nocard seed=2 loss0=4.3962 loss1=2.6834 top1_mode=0.529 item_top1=0.228 produce_pred=0.000
SMOKE_MEAN arm=card   loss0=4.3378 loss1=2.9034 top1_mode=0.529 item_top1=0.185 produce_pred=0.000 repeats=3
SMOKE_MEAN arm=nocard loss0=4.3962 loss1=2.6822 top1_mode=0.529 item_top1=0.230 produce_pred=0.000 repeats=3
SMOKE_VS produce_card=0.000 produce_nocard=0.000 delta=+0.000 item_card=0.185 item_nocard=0.230 delta=-0.045
SMOKE_CARD_FAIL GATE card produce_pred=0.000 < 0.180
SMOKE_CARD_FAIL GATE card item_top1=0.185 < 0.620
SMOKE_CARD_NOT_OK problems=2
```

(One earlier `--repeats 1` run is also in the transcript: card 0.131 / nocard 0.234. The card
arm's item top-1 moved between 0.131 and 0.185 across driver versions while the card-less control
stayed 0.23-0.23; neither ever reached 0.62, and the `produce_pred` verdict is identical in every
run.)

Direct `_abl_eval` confirmation of the same two checkpoints:

```
ABL_MODEL  model=card   global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL   model=card   tier=in-corpus n=4090 top1_mode=0.529 ... top1_item_id=0.185 top5_item_id=0.502
ABL_MIX    model=card   tier=in-corpus collapse=1.000 label={'ATTACK': 0.529, 'PRODUCE': 0.262, 'BUILD': 0.173, 'SCOUT': 0.035, 'DEPLOY': 0.0} pred={'ATTACK': 1.0}
ABL_MODEL  model=nocard global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL   model=nocard tier=in-corpus n=4090 top1_mode=0.529 ... top1_item_id=0.234 top5_item_id=0.689
ABL_MIX    model=nocard tier=in-corpus collapse=1.000 ... pred={'ATTACK': 1.0}
```

## 5. Self-review (the four checks asked for)

- **(a) `masked_logits_v2` / `choose()` see the right width with a card.** Measured, not assumed:
  carded forward returns `logits["item_id"].shape == (B, 1024)`; group 2 now asserts this and
  asserts that `masked_logits_v2` still forbids a column under a 1024-wide item mask.
  `runs/_abl_eval.py` (which deploys through masked argmax) and `env/_bc_parity_check.py` both ran
  on carded/card-less checkpoints without a shape complaint.
- **(b) `load_model_state` still strict-loads a card-less ckpt into a card-less model.** Group 3
  asserts fresh/unexpected/resized are all empty for that pair; and the real old checkpoint
  `runs/commander_p5.pt` loads with `load={'resized': [], 'fresh': [], 'unexpected': []}` (§6).
  `load_model_state` itself was not edited.
- **(c) `item_bias` initialised to zeros, not random.** Asserted in group 2
  (`item_bias.abs().max() == 0`), and it is `torch.zeros(ACTION_HEADS["item_id"])` in `__init__`.
- **(d) No new required positional argument anywhere.** `forward()` keeps
  `forward(entities, global_vec, grid, ...)`; `__init__`'s card parameters are keyword with
  `None` defaults; `build_policy(ckpt, global_dim)` takes the dict it replaced. All eight call
  sites were converted to `build_policy`, and the full battery above runs those paths.

## 6. Old-checkpoint / old-corpus constraint (verified)

`runs/commander_p5.pt` through the real eval path, in-corpus tier:

```
ABL_MODEL model=p5 global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL  model=p5 tier=in-corpus n=4090 top1_mode=0.760 top1_group=0.986 top1_unit_slot=0.747
          top1_target_slot=0.299 top1_target_cell=0.004 top1_item_id=0.623 top1_queue=0.747
          top1_repeat=0.825 top5_item_id=0.980
ABL_MIX   model=p5 tier=in-corpus collapse=0.651 label={'ATTACK': 0.529, 'PRODUCE': 0.262, ...}
          pred={'ATTACK': 0.651, 'BUILD': 0.197, 'PRODUCE': 0.102, 'SCOUT': 0.05}
```

Every number equals the pre-Task-2 `runs/p5_eval.log` line for that tier, and
`env/_bc_parity_check.py --data runs/commander_bc3c.npz --model runs/commander_p5.pt` reproduces
its pre-change result. Read-only files re-checked after all runs:

```
b4f8e6a31494c67931939811668356bb  runs/commander_bc3.npz   (unchanged; never written)
3e245b9e1a6b05eec7f839b2a5f98223  runs/commander_bc3c.npz  (unchanged; never written)
00d613368a48dd9b1e37d6c6d4a41222  runs/commander_p5.pt     (unchanged)
4f261603aae736858f9eebc4424df0fd  runs/type_features.npz   (input card, unchanged)
```

No `allow_pickle=True` anywhere in the new code (`np.load(..., allow_pickle=False)` in
`load_rule_card` and in the driver). No game engine was launched:
`python.exe runs/_instance_guard.py --instance env127` -> `GUARD_FREE instance=env127 tunnel=50127`,
and `Get-Process gamemd-spawn-ra2yrcpp` count = 0 at the end of the task. Everything run was
offline (code + tests + offline BC smoke + offline scoring).

## 7. Why the gate is not met (mechanism, measured)

1. **Both arms are single-class at 200 steps.** `collapse=1.000`, `pred={'ATTACK': 1.0}` in the
   card *and* card-less arm, so `pred PRODUCE` is 0.000 in both by construction — the 0.18 bar is
   unreachable at this budget for any architecture. `top1_mode=0.529` is exactly the majority
   class share (`label ATTACK 0.529`), i.e. both arms learned "always ATTACK" and stopped there.
   This is the budget/optimisation wall the #99 attribution already documented: P5 needed
   **10240 steps** to reach `pred PRODUCE 0.102`, i.e. 51x the smoke budget, and even then it was
   below its own label share 0.262.
2. **The card as written does not help the item head at 200 steps; it slightly hurts**
   (0.185 vs 0.230, top-5 0.502 vs 0.689). Two measured reasons:
   - *Scale/conditioning*: `entities` columns are all clipped to [0,1] (corpus max 1.000) while
     the card columns are raw rule quantities — over known rows `damage` reaches **41.67**,
     `power` **10.00**, `max_hp` **5.00**, `range` 2.08, `cost` 2.50, `tech_level` 1.50. Mean
     per-token L2 on real (non-pad) entity tokens: card **3.31** vs entity **1.75**. The
     concatenated encoder therefore gets a 10-column [0,1] block and a 29-column block ~2x its
     norm with heavy tails, and no rescaling was introduced (the plan did not authorise one).
   - *Not a coverage or identifiability problem*: in the in-corpus tier, all 56 item ids that
     ever appear as legal are `known` rows, all rows the corpus actually references are `known`
     (frac 1.000 over 463995 real entity tokens), and the **18 distinct labelled item ids map to
     18 distinct 29-dim card rows** — so a card-only head has ceiling 1.000 on this corpus. The
     shortfall is fitting/budget, not card collisions, and no imputation is masking anything.
3. Consequence for the plan's premise: the card gives the head shared static structure, but on
   this corpus that structure cannot be *learned* within 200 steps because the mode head never
   leaves the majority class, so the item head is trained on the greedy-ATTACK context only.
   The gate as written measures both at once; it fails on both.

**Beyond-plan diagnostic (measured, completed 05:42):** the same card arm at P5's real budget —

```
python.exe env/train_commander_bc_v2.py --data runs/commander_bc3c.npz \
    --out runs/abl/bc_card20.pt --no-balance --epochs 20 --device cuda   # card on by default
```

(20 x 4090/8 ~ 10225 steps, log `runs/abl/train_card20.log`, whose header confirms
`COMMANDER_V2_BC_RULE_CARD source=runs/type_features.npz dim=29 known=549/1024` and whose last
line is `COMMANDER_V2_BC_SAVED runs\abl\bc_card20.pt`; the final epoch line reads
`COMMANDER_V2_BC_EPOCH 19 mode=0.680 ... item_id=3.001`). Its metadata is identical to
`runs/commander_p5.pt` (same data, samples_total 4090, scenario_dropout 0.2, scenario_mode
conditioned, balance none, 20 epochs) except for the four `rule_card*` keys, so the two arms are
matched-budget and differ only by the card. Scored with the same tool
(`python.exe runs/_abl_eval.py --model card20=runs/abl/bc_card20.pt --val in-corpus=runs/commander_bc3c.npz --val held-out=runs/abl/val_c4.npz --device cuda`):

```
ABL_MODEL model=card20 global_dim=16 load={'resized': [], 'fresh': [], 'unexpected': []}
ABL_EVAL  model=card20 tier=in-corpus n=4090 top1_mode=0.707 top1_group=0.979 top1_unit_slot=0.733 top1_target_slot=0.201 top1_target_cell=0.000 top1_item_id=0.442 top1_queue=0.716 top1_repeat=0.764 top5_item_id=0.857
ABL_CE    model=card20 tier=in-corpus ce_mode=0.669 ce_item_id=2.934 (5s)
ABL_MIX   model=card20 tier=in-corpus collapse=0.654 label={'ATTACK': 0.529, 'PRODUCE': 0.262, 'BUILD': 0.173, 'SCOUT': 0.035, 'DEPLOY': 0.0} pred={'ATTACK': 0.654, 'BUILD': 0.188, 'PRODUCE': 0.112, 'SCOUT': 0.046}
ABL_EVAL  model=card20 tier=held-out n=178 top1_mode=0.669 ... top1_item_id=0.389 top5_item_id=0.844
ABL_MIX   model=card20 tier=held-out collapse=0.629 label={'ATTACK': 0.494, 'PRODUCE': 0.287, 'BUILD': 0.219} pred={'ATTACK': 0.629, 'BUILD': 0.32, 'PRODUCE': 0.051}
```

Against P5 (card-less, same corpus, same 20 epochs; in-corpus from §6, held-out from
`runs/p5_eval.log`):

| tier | metric | P5 (no card) | card20 (card) |
|---|---|---|---|
| in-corpus | pred PRODUCE | 0.102 | **0.112** |
| in-corpus | top1_mode | 0.760 | 0.707 |
| in-corpus | **top1_item_id** | **0.623** | 0.442 |
| in-corpus | CE item_id | 1.590 | 2.934 |
| held-out | **top1_item_id** | 0.244 | **0.389** |
| held-out | top5_item_id | 0.889 | 0.844 |
| held-out | pred PRODUCE | 0.034 | **0.051** |

Reading: **the Step 6 bar is missed at 51x the budget too** (PRODUCE 0.112 < 0.18; in-corpus item
top-1 0.442 < 0.62), so the failure is not a smoke-budget artifact alone. But the shape is not
"the card is useless": it moves the item head in opposite directions on the two tiers — less
in-corpus memorisation (top-1 0.623 -> 0.442, CE 1.590 -> 2.934, because a 1024-way head
constrained to a 29-dim card cannot fit per-id quirks) and clearly better cross-map generalisation
(held-out top-1 0.244 -> 0.389, +59% relative), which is exactly the mechanism the plan claimed
for the card. PRODUCE rises slightly (0.102 -> 0.112 in-corpus, 0.034 -> 0.051 held-out) and
neither arm is near the label share 0.262/0.287. A 1024-way item head's own gate value (0.62) was
an in-corpus memorisation number, so the gate as written penalises precisely the trade the card
buys — stated as a finding, **not** as a reason to move the gate.


## 8. Deviations from the plan text

1. **Step 1 test 3** replaced by non-circular shape parity, per the controller ruling recorded in
   the ledger's conflict table. (The plan's "same 20 keys" count was never recorded from the
   pre-change model, so asserting it would have been asserting a guess.)
2. **Step 5/6 measurement harness**: the plan described running the trainer and then
   `runs/_abl_eval.py` by hand. I wrote `runs/_smoke_card.py` so the two arms are guaranteed to
   share data, budget, batch size, device and seed handling, and so the gate is a script assert
   (exit 1) that a batch preflight can call — not an eyeballed log diff. It only ever writes
   `runs/_smoke_*.pt`.
3. **Extra keyword arguments** `--rule-card` (default `runs/type_features.npz`, `none` disables)
   and `--max-steps` were added to the trainer; `--max-steps` exists only so the smoke is a real
   budget cap, defaults to unlimited, and is validated >= 0. The card is on by default, so a
   plan-literal `python env/train_commander_bc_v2.py ...` command line picks it up unchanged.
4. **Checkpoint format extended additively** (`rule_card`, `rule_card_known`, `rule_card_dim`,
   `rule_card_source`, `max_steps`, `loss_curve`). Card-less checkpoints are unchanged, and card
   tensors must be joined with plain-Python metadata because `weights_only=True` refuses numpy
   scalars.
5. `env/train_commander_ppo_v2.py` was touched even though the plan's Step 4 lists only BC/eval
   sites: it constructs `CommanderPolicyV2` and saves checkpoints, so leaving it would have made
   the next PPO run silently drop the card. Its `save_checkpoint` now stores the card buffers.

## 9. Not verified / caveats

- **The 20-epoch card-vs-P5 comparison is single-seed and one config point.** It answers "is the
  gate failure only a smoke-budget artifact" (no) and shows the generalisation direction, but
  `runs/commander_p5.pt` is the historical checkpoint rather than a card-less re-run under the
  current code, no repeats were run, and the trainer logs config lines but not argv, so
  lr/batch-size equality is inferred from the identical logged lines + defaults. Task 3's
  `--seed` repeats are the missing control for any claim stronger than "direction changed".
- **Nothing in this report claims the card clears the gate.** At both budgets the card arm is
  below 0.18 PRODUCE and below 0.62 in-corpus item top-1.
- **Held-out and near-map tiers were not run for the smoke checkpoints.** The gate only names the
  in-corpus tier; the smoke arms are single-class, so out-of-corpus numbers would be noise on
  checkpoints that will be discarded. `runs/_smoke_card.py` is wired to accept other tiers but
  was not pointed at them.
- **PPO-side card path is compile-and-import verified only** (no PPO run was launched — starting
  training without a stated judging criterion is outside my remit and outside the task).
- **`rule_card_known` is carried, not yet consumed by the loss.** Unknown card rows are exactly
  zero (asserted at load time), so no imputation happens; but nothing currently *penalises* or
  *gates on* a prediction landing on an unknown row. If the card is kept, using `rule_card_known`
  (e.g. to mask or to reweight item supervision) is a deliberate open decision, not an oversight
  to paper over here.
- `runs/commander_bc3.npz` genuinely has no `entity_flags` column yet (`FAIR_CHECK_UNAVAILABLE`),
  so the fairness re-check on the real corpus is still blocked on a collection batch — the same
  caveat Task 1 carried.
