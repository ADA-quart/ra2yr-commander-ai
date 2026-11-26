# SDD ledger — plan: ai/docs/plan-2026-10-23-observation-rules-card.md

Pre-flight conflict scan (pairs sharing a file or interface):

| pair | what one produces vs the other consumes | found | ruling |
|---|---|---|---|
| Task 0 (done) ↔ Task 1 | both edit `env/dagger_commander.py`; Task 1 adds OBS_VERSION + `_dump` key | no conflict, Task 0 is landed and tested (TEST_DAGGER_LABEL_OK n=8) | sequential, Task 1 edits on top |
| Task 1 ↔ Task 2 | Task 2 edits the model-construction call sites including `env/dagger_commander.py:160` | same file, different regions (collector dump vs model ctor) | run Task 2 AFTER Task 1, never in parallel |
| Task 2 Step 3 ↔ `load_model_state` | decomposition removes `heads.item_id` when a card is present | `load_model_state` treats a missing target key as "fresh" and an extra source key as "unexpected" -> an old card-less ckpt still loads into a card-less model, and strict load is preserved | accepted; Task 2 test 4 pins the round-trip |
| Task 2 Step 1 test 3 | plan text says "state_dict 键集合与改造前记录的 20 个键一致" | circular: the key count is a guess, and a hardcoded count is a test that can pass while the architecture broke | RULING: implementer must instead assert, for `rule_card=None`, `heads.item_id.weight.shape == (1024, hidden)` and `entity_encoder[0].in_features == ENTITY_DIM` — non-circular shape parity |
| Task 1 grid[0] | block-max would loosen MOVE legality | 44/44 passability probes were measured against centre sampling | scope limited to grid[1]; grid[0]/grid[2] untouched, stated in the plan |
| Task 2 ↔ Task 3 | both edit `env/train_commander_bc_v2.py` | overlapping file | sequential |

Global constraints carried: ra2ai python only; bc3 npz read-only (md5 b4f8e6…); no allow_pickle; env/ read-only while a batch runs (currently GUARD_FREE env127, no batch); OBS_VERSION bump keeps old-loader branches; card is public static game data, `entity_flags` offline-only.

Spec reachable: yes — ai/docs/route-2026.md (#99 section with the P7 two-arm table) + memory ra2-learner-rule-knowledge-gap.md + the goal file.

## Task 1: complete (2026-10-23, closes #101 + #98)

Files (md5 after the edit):
`1d2fc899e620268077e8d09e4ab31e94` env/commander_observation.py — `_resize_map_max` added, `grid[1]` block-max, `entity_flags` int32 column out of `encode`
`eec79074729494386420b67e70e510cc` env/dagger_commander.py — `OBS_VERSION = 4`, `_dump()` writes `entity_flags`, `DAGGER_FLAGS_MISSING` fallback (Task 0's `is_dead_label` untouched)
`5e3f2dbee2830f1a36a8c73caf4a3f02` env/merge_commander.py — concatenates `entity_flags`, zero-fills missing shards with `MERGE_FLAGS missing=N`, merged `obs_version` now `max()` of the shards
`55e6799ef0037823b1bf742208f11445` env/test_obs_fairness.py (new)
`8029d6206b326a9ede2f0963d7e45818` runs/_fair_check_corpus.py (new)

Test output (interpreter `C:\Users\Alpha\.conda\envs\ra2ai\python.exe`, all exit 0):

```
TEST_FAIRNESS_OK n=4
COMMANDER_POLICY_V2_OK 8 cell_logits 4096
COMMANDER_POLICY_OK entity_dim (16, 10) grid (4, 64, 64) heads 8
TEST_DAGGER_LABEL_OK n=8
FAIR_OBSERVATION_OK visible_objects=2
NATIVE_COMMANDER_ADAPTER_OK generation=77 calls=8
RECORDER_PAYLOAD_TEST OK
FAIR_CHECK_UNAVAILABLE npz=C:\Projects\hsjj\ai\runs\commander_bc3.npz
MERGE_FLAGS missing=1 / COMMANDER_MERGE_OK samples=6 dropped=0 contract=2 / FAIR_CHECK rows_enemy=0 discovered_set=0 leaked=0 obs_version=4
```

Read-only corpus untouched: `b4f8e6a31494c67931939811668356bb runs/commander_bc3.npz` (re-checked after the run). No engine process started.
Deviations + unverifiable items: `runs/_sdd/plan-2026-10-23-observation-rules-card/task-1-report.md` §5/§7
(plan's own test snippet asserted `block[7, 5]` while its fixture comment says coarse block (5, 7) — the row axis comes first, so the plan version could never pass; index corrected, fixture kept.
Constant reused is `OBJECT_DISCOVERED` (`native_commander_adapter.py:80`), there is no `OBJECT_FLAGS_DISCOVERED`.)

Task 1: complete (spec PASS / quality APPROVE, no Critical). Reviewer file
task-1-review.md; implementer file task-1-report.md.
Fix round R1 applied by the controller (four small edits, resume-by-agent
unavailable in this harness, so the ruling was executed inline rather than as a
second dispatch):
  I3 -> commander_observation.py comment at known_frac tying the v3/v4 break to OBS_VERSION.
  I2 -> record_commander_harness.py no longer stamps a literal 3: it imports OBS_VERSION and
         writes entity_flags from the samples it already collects ({**obs} carried the new key).
  I1 -> runs/_fair_check_corpus.py separates flags_absent from leaked. A live object always has
         bit 0 set in its flags word (that bit IS `alive`), so flags == 0 can only mean a
         zero-filled merge column; counting it as a leak would have blocked a batch on old shards.
Regression after R1: TEST_FAIRNESS_OK n=4 / TEST_DAGGER_LABEL_OK n=8 /
COMMANDER_POLICY_V2_OK 8 cell_logits 4096 / FAIR_CHECK_UNAVAILABLE npz=runs/commander_bc3.npz /
bc3 md5 b4f8e6a31494c67931939811668356bb unchanged. OBS_VERSION now has ONE owner
(commander_observation.py); dagger imports it.

## Task 2: complete (2026-10-23, #88 — Steps 1..7) — status DONE_WITH_CONCERNS, Step 6 gate NOT met

Rule card `runs/type_features.npz` (1024x29, 549 known) injected into `CommanderPolicyV2` as
buffers: entity encoder input `ENTITY_DIM -> ENTITY_DIM+29`, and `heads.item_id` replaced by
`item_ctx(h) @ rule_card.T + item_bias` (still 1024 columns). The card row is recovered inside
`forward()` from `entities[..., 5]`, so `forward()`'s signature and every call site's argument
list are unchanged; card-less models are byte-for-byte the old architecture. `entity_flags` is
never a policy input. `load_rule_card()` raises if any `known==False` row carries values, so the
no-imputation rule is enforced by code, not comment.

Files (md5 after the edit):
`3ed10739c4a22daf988dcc6bd4b3fcbd` env/commander_policy_v2.py — RULE_CARD_DIM/ROWS/DEFAULT, load_rule_card, _type_index, card buffers, item decomposition, build_policy()
`96b0fc36a5d4d9fcb85a5f9067fee055` env/train_commander_bc_v2.py — --rule-card / --max-steps, COMMANDER_V2_BC_RULE_CARD/_STEP_LIMIT/_LOSS, ckpt gains rule_card(+_known/_dim/_source, plain ints)
`b9038097cc451309f92a76bc4353f855` env/test_rule_card.py (new) — 4 groups
`31a4124f615be2d0f6029a324c6740d1` runs/_smoke_card.py (new) — paired card/card-less 200-step smoke + gate assert (exit 1)
`d9f90e932b60f5caca20fa7a78c0a544` env/dagger_commander.py, `a9f3d3a01a34083fbcfa306ca1da5621` env/eval_commander_v2.py, `ec28e7a2ddde1b9f6c9a207332f53fe9` env/eval_commander_v2_harness.py, `96d7931c12a6ca42a81b9c7e56b885fc` env/_bc_parity_check.py, `558bdce611dfda6968f73fa04ba7443a` env/train_commander_ppo_v2.py, `75f741189724e4711001c4fb65bc5edf` runs/_abl_eval.py — all model-construction sites -> build_policy(ckpt, global_dim)
`f3c3aba0e7a9081f7a42bedab37e0a0f` env/commander_observation.py — NOT touched (Task 1 version)

TDD: step 1 first run failed as required
(`ImportError: cannot import name 'RULE_CARD_DIM' from 'env.commander_policy_v2'`, exit 1);
group 4 also failed (exit 1) until the checkpoint save path stopped writing a numpy scalar, which
`weights_only=True` rejects. Final green run:

```
TEST_RULE_CARD type_index             ok
TEST_RULE_CARD card_in_graph          ok
TEST_RULE_CARD cardless_isomorphism   ok
TEST_RULE_CARD ckpt_roundtrip         ok
TEST_RULE_CARD_OK groups=4                                    exit 0
```
Regression battery all exit 0: COMMANDER_POLICY_V2_OK 8 cell_logits 4096 / FAIR_OBSERVATION_OK
visible_objects=2 / TEST_DAGGER_LABEL_OK n=8 / FAIR_CHECK_UNAVAILABLE npz=runs/commander_bc3.npz.
`python -m py_compile` over the ten touched files: PY_COMPILE_OK.

Step 6 gate (200 steps, in-corpus tier runs/commander_bc3c.npz, masked argmax, repeats=3):

```
SMOKE_MEAN arm=card   loss0=4.3378 loss1=2.9034 top1_mode=0.529 item_top1=0.185 produce_pred=0.000 repeats=3
SMOKE_MEAN arm=nocard loss0=4.3962 loss1=2.6822 top1_mode=0.529 item_top1=0.230 produce_pred=0.000 repeats=3
SMOKE_VS produce_card=0.000 produce_nocard=0.000 delta=+0.000 item_card=0.185 item_nocard=0.230 delta=-0.045
SMOKE_CARD_FAIL GATE card produce_pred=0.000 < 0.180
SMOKE_CARD_FAIL GATE card item_top1=0.185 < 0.620
SMOKE_CARD_NOT_OK problems=2
```
Gate numbers: **with card pred PRODUCE 0.000 / item top-1 0.185; card-less control 0.000 / 0.230**.
Both arms collapse to one predicted mode at 200 steps (`ABL_MIX ... collapse=1.000
pred={'ATTACK': 1.0}`, `top1_mode=0.529` = the label ATTACK share), so 0.18 PRODUCE is
unreachable for any architecture at that budget. Gate left as written — not loosened, not
"fixed", no re-collection proposed.

Old-ckpt / old-corpus constraint verified: `runs/commander_p5.pt` through the real eval path
gives `load={'resized': [], 'fresh': [], 'unexpected': []}`, in-corpus top1_mode=0.760
top1_item_id=0.623, `pred={'ATTACK': 0.651, 'BUILD': 0.197, 'PRODUCE': 0.102, 'SCOUT': 0.05}` —
identical to runs/p5_eval.log; `_bc_parity_check.py` on P5 unchanged. Read-only after every run:
bc3 `b4f8e6a31494c67931939811668356bb`, bc3c `3e245b9e1a6b05eec7f839b2a5f98223`,
p5 `00d613368a48dd9b1e37d6c6d4a41222`, card `4f261603aae736858f9eebc4424df0fd`. No engine run
(`GUARD_FREE instance=env127 tunnel=50127`, gamemd process count 0), no allow_pickle anywhere.

Beyond-plan diagnostic (does NOT change the gate verdict): card arm at P5's budget
(`--epochs 20` -> runs/abl/bc_card20.pt, log runs/abl/train_card20.log) vs the historical
card-less P5, same corpus/config/metadata:
in-corpus PRODUCE 0.112 (vs 0.102), item top-1 0.442 (vs 0.623), CE item 2.934 (vs 1.590);
held-out item top-1 0.389 (vs 0.244), PRODUCE 0.051 (vs 0.034). So the bar is missed at 51x
budget too, and the card trades in-corpus memorisation for cross-map generalisation — the
mechanism it was bought for, but not the absolute numbers the gate names. Card rows also break
the encoder's [0,1] convention (over known rows damage 41.67, power 10.00, max_hp 5.00; mean
non-pad token L2 card 3.31 vs entity 1.75), and identifiability is NOT the ceiling (all 18
labelled ids have distinct 29-dim rows, all 56 legal ids card-known).

Deviations + unverifiable items: `runs/_sdd/plan-2026-10-23-observation-rules-card/task-2-report.md` §8/§9 — in short: test 3 per the
controller ruling (shape parity, not the plan's key count); the measurement is a script
(`runs/_smoke_card.py`) not hand-run commands; `--rule-card`/`--max-steps` added; checkpoint keys
extended additively; `env/train_commander_ppo_v2.py` converted too so a future PPO run keeps the
card; `rule_card_known` is carried but not yet consumed by the loss; the P5-vs-card20 comparison
is single-seed (Task 3's `--seed` repeats are the missing control).

## Task 2 fix round R1 (2026-10-23, controller-driven) — status: fixes landed & tested, GATE FAILED at P5 budget

Controller ruling recorded verbatim: **the 200-step Step 6 gate was unreachable at any
architecture (both arms collapse to one predicted mode at that budget, `pred={'ATTACK': 1.0}`,
`pred PRODUCE = 0.000` in both) and was re-registered at the P5 budget with the gate's substance
(PRODUCE lift, no in-corpus item regression) unchanged.** Re-registered pass criteria:
arm B (carded) `pred PRODUCE >= arm A + 0.05` AND arm B in-corpus `top1_item_id >= arm A - 0.02`.

Two defects fixed:
1. **Card violated the [0,1] observation convention** (measured over the 549 known rows:
   damage 0..41.67, power -1..10, max_hp 0.001..5 vs entity features all `min(x/scale,1)`).
   Fixed in the builder `runs/_rules_obs_build.py`: `column = clip(offset + raw/scale, 0, 1)`
   with one documented reference per column, written back into the npz as `scales`/`offsets`/`norm`:
   pos-scale refs (raw units): cost 5000, damage 5000, cooldown 20, burst 2, speed 1, sight 12,
   max_hp 6000, build_time 50, storage 200, the 4 flag columns 1, the 11 verses columns share
   ref 4 (observed max 4.0 -> exactly 1.0); centred (offset 0.5, sat-ref = 2*max|raw|):
   range 50, minimum_range 16, tech_level 30, armor_id 20, power 4000
   (== the controller formula `clip(0.5 + x/20)` on the old /200 column).
   Verified after regen: all 29 columns of known rows inside [0,1] (min 0.0000 max 1.0000),
   the 475 unknown rows exactly zero with `known=False` (unchanged set), and the rescale really
   happened (damage |new-old| max 40.67, power 9.0). New card md5:
   `04cf3d8d3d8123bce88555edab2f5ae7` (old `4f261603aae736858f9eebc4424df0fd`, pre-fix copy kept at
   `runs/_fix2_type_features_prev.npz`). Regenerate with:
   `python runs/_rules_obs_build.py --idname runs/_idname_full.json --idname runs/_idname_recovered.json --out runs/type_features.npz`
2. **The bilinear form REPLACED the flat item head** (in-corpus item top-1 0.623 -> 0.442).
   Now additive: `logits["item_id"] = heads.item_id(h) + item_ctx(h) @ rule_card.T + item_bias`,
   `heads.item_id` kept, `item_ctx` weight+bias zero-initialised (carded == card-less at init;
   asserted to 1e-6 in the test via a trunk hook), `item_bias` kept and zero-init.
   `rule_card_known` resolution: the pad/unknown-stay-zero invariant was verified to hold
   (builder never writes unknown rows; `load_rule_card` raises otherwise), so nothing consumes
   the buffer and it was DELETED from the model, `build_policy`, the BC payload and the PPO
   save path; legacy `rule_card_known` keys in old checkpoints are ignored (group 4 pins this).

TDD red first: with the extended tests and the old code,
`TEST_RULE_CARD_FAIL card_in_graph rule_card_known-still-model-state / heads.item_id-missing-with-card /
item_ctx-not-zero-initialised max=6.250e-02` and `TEST_RULE_CARD_FAIL ckpt_roundtrip card-out-of-range
min=-1.0000 max=41.6667`; after the fixes: `TEST_RULE_CARD_OK groups=4` (exit 0).
Regression battery all exit 0: COMMANDER_POLICY_V2_OK 8 cell_logits 4096 / FAIR_OBSERVATION_OK
visible_objects=2 / TEST_DAGGER_LABEL_OK n=8 / FAIR_CHECK_UNAVAILABLE npz=runs/commander_bc3.npz /
PY_COMPILE_OK (6 touched files + 5 call-site files). `runs/commander_p5.pt` loads
`{'resized': [], 'fresh': [], 'unexpected': []}` and its three-tier `_abl_eval` numbers are
reproduced exactly (in-corpus 0.760/0.623/PRODUCE 0.102, held-out 0.713/0.244).

Files (md5 after the edit):
`eb68212ee70ccec10eba6aec70ff4f48` env/commander_policy_v2.py — additive card head, zero-init item_ctx, rule_card_known buffer deleted
`61f22aa4994d9c7089908dd955c20907` env/train_commander_bc_v2.py — constructor without known, payload stops writing rule_card_known (log line keeps it)
`4b0e0fbde9d5d9ab920ce677ea2e9b96` env/train_commander_ppo_v2.py — PPO save drops rule_card_known
`87e790a67ecb3648a4c1d09d40c4363d` env/test_rule_card.py — additive-head + init-identity + [0,1] range + legacy-key assertions
`0f5e9108f2c030e9c73c0adae25b2a16` runs/_rules_obs_build.py — per-column [0,1] normalisation, scales/offsets/norm written to npz, stats printed
`7444ad68cbd3fae00edf56f2abaecfc4` runs/_smoke_card.py — gate re-registered as the paired delta rule (produce-delta >= 0.05, item-delta >= -0.02)
`04cf3d8d3d8123bce88555edab2f5ae7` runs/type_features.npz — regenerated normalised card (549 known, set unchanged)
NOT touched: env/commander_observation.py (`f3c3aba0e7a9081f7a42bedab37e0a0f`, OBS_VERSION 4 owned there).

Re-measurement (P5 recipe from runs/p5_train.log header: bc3c, `--no-balance`, 20 epochs,
defaults lr 1e-4 / batch 8, cuda; arms re-run under the current code as
`runs/_fix2_armA.pt` card-less control and `runs/_fix2_armB.pt` carded; scoring
`runs/_fix2_eval.log`):

```
A (card-less): in-corpus top1_mode=0.727 item=0.496 pred PRODUCE=0.129 | held-out item=0.311
B (carded)   : in-corpus top1_mode=0.731 item=0.435 pred PRODUCE=0.122 | held-out item=0.322
gate: produce delta B-A = -0.007 (< +0.05 FAIL); item delta B-A = -0.061 (< -0.02 FAIL)
```

**Task 2 fix R1: GATE FAILED (both criteria). Card does not ship; no engine batch, no threshold
tuning, no victory claimed on the +0.011 held-out item column.** Full report:
`task-2-fix1-report.md`. Read-only after every run: bc3 `b4f8e6a31494c67931939811668356bb`,
bc3c `3e245b9e1a6b05eec7f839b2a5f98223`, p5 `00d613368a48dd9b1e37d6c6d4a41222`. Offline only;
`GUARD_FREE instance=env127 tunnel=50127`, no allow_pickle anywhere.
Caveats: single seed (Task 3 `--seed` pending) and arm A itself re-trains below the deployed P5
numbers (0.496 vs 0.623 in-corpus item) — run-to-run variance at this corpus size is the leading
suspect for the -0.061 item delta; the gate numbers are paired A-vs-B under this code, not P5.



Task 2: NOT COMPLETE — gate failed twice, for two different reasons, and the second reason is the
live finding.
  R1 fixed two real defects (controller-measured): the card was concatenated RAW into an entity
  vector whose every existing column is min(x/scale,1) -- damage reached 41.67 and power spanned
  -1..10, i.e. up to 40x the 10 normalised columns beside it; and my own design replaced the
  Linear(hidden,1024) item head with a rank-29 bilinear form, which deleted memorisation capacity
  (in-corpus item 0.623 -> 0.442) instead of adding structure. Now: builder normalises
  clip(offset + raw/scale, 0, 1) with refs persisted as scales/offsets/norm in the npz
  (type_features.npz md5 04cf3d8d3d8123bce88555edab2f5ae7), and the item head is additive with
  item_ctx zero-initialised so a carded model equals the card-less model at init and warm starts
  are undisturbed. rule_card_known verified dead and deleted. TEST_RULE_CARD_OK groups=4.
  RULING on my own gate text (recorded, not silently edited): the Step 6 bar (200 steps, pred
  PRODUCE >= 0.18) was unreachable at any architecture -- both arms emit pred={'ATTACK':1.0},
  collapse=1.000 -- so it was re-registered at the real P5 budget as a PAIRED delta rule with the
  gate's substance unchanged (PRODUCE lift, no in-corpus item regression).
  Result at P5 recipe (bc3c, --no-balance, 20 epochs): pred PRODUCE card-less 0.129 vs carded
  0.122; in-corpus item top-1 0.496 vs 0.435; held-out item 0.311 vs 0.322. FAIL on both clauses.
  Card does NOT ship on this evidence. #88 stays open, and the verdict is provisional because of
  the second reason: the card-less control re-trained today scores item 0.496 while the DEPLOYED P5
  checkpoint scores 0.623 on the same tier with the same recipe -- single-seed run-to-run variance is
  the same order as the effect being judged. That makes #97 (--seed + repeats) a prerequisite for
  ANY A/B verdict, not a reproducibility nicety, and it retroactively warns that some earlier
  single-run comparisons in this project (the #220 diversity verdict, the three-axis ablation)
  were measured at the same noise floor.
  Next: Task 3 (#97) first, then re-run the paired card A/B with >=3 replicates per arm and judge
  the gate on mean +/- spread instead of a single draw.

---

Task 3: complete

`env/train_commander_bc_v2.py` now takes `--seed INT` (default 0). `seed_run()` seeds `random`,
`numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all` and returns a
`torch.Generator` that is handed to the DataLoader (`shuffle=True, generator=gen`) and to
`WeightedRandomSampler` -- the DataLoader's permutation comes from that generator, not from the
global seeds, so setting only the globals is the classic false-repro. The seed is printed as the
first line of every training log (`COMMANDER_V2_BC_SEED seed=N device=… shuffle_generator=1`)
and written into the checkpoint payload (`"seed"`), so an artifact states its own draw. No
hyperparameter, loss or data filter changed (AdamW/lr/batch/clip/masked_ce/filters untouched).

Test (written first, run red on `error: unrecognized arguments: --seed 0`, then green):
`env/test_bc_seed.py` subprocesses the real trainer three times at `--no-balance --max-steps 60`
on `runs/commander_bc3c.npz` (seed S, S, S+1) and compares `heads.mode.weight` +
`heads.item_id.bias` from the saved state dicts, plus the recorded `loss_curve`, and asserts each
checkpoint states the seed that made it. Outputs `runs/_seed_{a,b,c}.pt` are deleted by the test
(rc=0 verified both devices).

    TEST_SEED same=1 diff=1 ok=1        (mode=near0.05 device=cuda steps=60 seeds=[0, 0, 1])
    TEST_SEED same=1 diff=1 ok=1        (mode=exact  device=cpu  steps=60 seeds=[0, 0, 1])

Reproducibility measured, not assumed: CPU same-seed gap = 0.000e+00 (bit-identical, loss curves
identical); CUDA same-seed gap = 1.467e-04 (mode.weight) / 2.682e-07 (item bias) against a
seed-to-seed gap of 1.225e-01 -> ratio 1.18e-03. The CUDA gap is cuDNN/cuBLAS reduction-kernel
nondeterminism (conv backward), which is not seedable; `torch.use_deterministic_algorithms(True)`
was deliberately NOT added (production runtime change + Windows ignores CUBLAS_WORKSPACE_CONFIG),
reported instead. Audit: no `np.random` usage anywhere in the trainer's dataset/index/split path
(the only call in the cluster is `env/eval_commander_v2.py:68`, outside it), no set/dict iteration
affecting batching, no dropout modules in the model, `num_workers=0`.

`runs/_card_repeat_ab.sh` written and `bash -n`-clean, NOT executed (controller runs it): P5's
recipe (`--data runs/commander_bc3c.npz --no-balance --epochs 20 --batch-size 8 --lr 3e-4`) ×
2 arms (`--rule-card none` / `runs/type_features.npz`) × `--repeats 3` seeds, one
`runs/_abl_eval.py` pass over in-corpus + held-out tiers, printing one line per (arm, seed) plus
per-arm `CARD_REPEAT arm=… mean/spread/min/max` for in-corpus `pred PRODUCE`, in-corpus
`top1_item_id`, held-out `top1_item_id` (+ `top1_mode`). ARMED-MARKER guard like `_p7_attr.sh`
(`runs/_card_repeat_armed`, re-checked before every arm and before scoring, rc 9) and
`runs/_instance_guard.py --instance env127` called at the same points even though it launches no
engine. lr/batch are not in `runs/p5_train.log`'s header; taken from the two documents that name
the command which produced it (route-2026 "P5 prior", recorder-plan Task 6 Step 1) and
env-overridable, because the fix-R1 arms ran at lr 1e-4 defaults and are not comparable on that.
The marker file was NOT created.

Files (md5 after the edit):
`87a7b68398fde9cfe70ed0f3cc32f2a4` env/train_commander_bc_v2.py — --seed, seed_run(), generator=gen on DataLoader + WeightedRandomSampler, payload seed, BC_SEED log line
`bd914da58ad002c2566ac1443785448d` env/test_bc_seed.py — new: 3-run same/different-seed bit comparison, seed-in-checkpoint assertion, cpu exact / cuda tolerance
`c5bf9a0d31fe859304a744b162905d1e` runs/_card_repeat_ab.sh — new: armed-guarded 2-arm x 3-seed production A/B + CARD_REPEAT summary (syntax-checked only)

Regression battery after the edit (all rc=0): `TEST_RULE_CARD_OK groups=4`,
`COMMANDER_POLICY_V2_OK 8 cell_logits 4096`, `TEST_FAIRNESS_OK n=4`, `TEST_DAGGER_LABEL_OK n=8`,
`FAIR_CHECK_UNAVAILABLE npz=runs/commander_bc3.npz` (unchanged), py_compile OK. Read-only after
every run: bc3 `b4f8e6a31494c67931939811668356bb`, bc3c `3e245b9e1a6b05eec7f839b2a5f98223`,
p5 `00d613368a48dd9b1e37d6c6d4a41222`, type_features `04cf3d8d3d8123bce88555edab2f5ae7`.
`GUARD_FREE instance=env127 tunnel=50127`; no engine launched; no allow_pickle anywhere. Full
report: `task-3-report.md`.

Concerns for the next A/B: (1) `runs/_smoke_card.py`'s `run_arm()` never passes `--seed` (its
per-rep `seed` only names files), so with `--repeats 3` all three draws of an arm now run at
seed 0 and differ only by kernel noise -- its `SMOKE_MEAN` spread is meaningless, and #88's
verdict must come from `runs/_card_repeat_ab.sh`; (2) batch scripts that call the trainer without
`--seed` (`runs/_ablation.sh:102,326`, `runs/_abl3_recipe.sh:69`) are now pinned to seed 0 --
fine for data-differing arms, wrong for replicate arms; (3) `runs/commander_p5.pt` carries no seed
key and can never be attributed to a draw, so it rides along as `p5_ref`, not an arm.
Next: run `runs/_card_repeat_ab.sh` (touch `runs/_card_repeat_armed`), then judge #88 on
mean +/- spread over 3 seeds per arm.

## Task 3 review (seed reproducibility) — verdict PASS, 4 findings parked

Reviewer seat: read-only, no engine, no training subprocess (GPU held by
`_card_repeat_ab.sh`). Spec compliance **PASS**; Critical **none**; I-1..I-4
parked. Ledger-level rulings:

- **I-3 is the one that changes how tonight's A/B must be read.** Confirmed in
  code: `entity_encoder` is `nn.Linear(ENTITY_DIM + self.rule_dim, 64)`
  (`commander_policy_v2.py:109-112`), built *before* `trunk`/`heads`
  (`:125-137`). `kaiming_uniform_` draws `out*in` numbers, so carded (39 in) vs
  card-less (10 in) consume different amounts of the global RNG and **every
  module after `entity_encoder` gets a different init at the same seed**.
  `Ruling: the 3-seed A/B is paired on data order and recipe, NOT on shared
  init — judge only the mean ± spread across seeds, never "seed s carded vs
  seed s nocard" as a paired delta.` Why it is acceptable: the init offset is
  random, not arm-correlated, so the mean stays unbiased; making inits identical
  would need per-module reseeding, a larger change than #88 justifies. Cost if
  wrong: the spread over 3 seeds is inflated by the init term, so a marginal
  pass is weak evidence — the gate must clear by more than the spread.
  Note `test_rule_card.py` never claimed cross-model weight identity: its
  assertion is *within* the carded model, that the card term adds 0 at init
  (`item_ctx` zeros → carded item logits == `heads.item_id(h)`), which stays
  true and is what protects a warm start.
- **I-1** `test_bc_seed.py:205` `checks["diff"] = gap_seed > 0.0` — a 1e-12 seed
  effect would pass. Measured value is 1.225e-01, so today's green is honest, but
  the assertion does not quantify. `Fix after the batch: gap_seed > 1e-4.`
- **I-2** `_named` (`:105-107`) silently drops tensors missing from a checkpoint,
  so the two probes can degrade to one without the gate noticing.
  `Fix after the batch: assert len(named[i]) == len(NAMED).`
- **I-4** the CUDA `same` tolerance (0.05, measured 1.2e-03) was calibrated at
  60 steps / lr 1e-4 while production arms run 20 epochs / lr 3e-4; kernel noise
  accumulates with steps, so "near-reproducible" is only proven inside the test's
  own budget. `Ruling: keep, but state the budget in the test docstring.`
- Not a defect, recorded so it is not re-litigated: `use_deterministic_algorithms`
  stays off — CPU is already bit-exact (0.0), the seed effect is ~800× the
  same-seed gap, and `CUBLAS_WORKSPACE_CONFIG` is unsupported on Windows.
- Reviewer also flagged (Minor): `test_bc_seed.py:88` has no `timeout=`, and it
  defaults to `--device cuda`. It is item 4 of the bc4 preflight, which runs only
  after this A/B releases the GPU; bundle the timeout fix with I-1/I-2.

## Gate tooling for #66 (built while the A/B held the GPU)

`runs/_check_corpus_gates.py` (thresholds written before any new data) +
`runs/_collect_bc4.sh` + `runs/_gates_selftest.py`.

| corpus | rows | obs_version | noop | outcome | target_cell | fairness | fail |
|---|---|---|---|---|---|---|---|
| bc3 | 4090 F | 3 F | **0** F | absent F | **145 / distinct 1** F | no flags F | 6 |
| bc3c | 4090 F | 3 F | 0 F | absent F | **1874 / distinct 571** P | no flags F | 5 |

bc3c's cell number lands within 0.6% of the pre-registered prediction ("约 1886
条"), which retro-validates #96's backfill. The selftest is what made the
`labelled = mask[i, label[i]]` definition load-bearing: counting "mask non-empty"
reports bc3's cell head as 4090 labelled / 2 distinct and hides the defect.
Three assertions, all green: pass A real thresholds → only `rows` + `target_cell`
fail; pass B thresholds lowered → fail=0 (green is reachable, so a real batch
cannot be blocked by a shape mis-read); pass C a genuine undiscovered-enemy row →
`leaked=4`, not absorbed by `flags_absent`. Pass C failed on the first run and
that failure was my fixture's bug (`flags[:,3] = ALIVE` instead of `0`), which is
exactly the class of error the selftest exists to catch.

Task 3 gate tooling, cell-head口径更正 (2026-10-23 23:17Z): the checker now re-uses
the trainer's own `coarse_cell`/`coarse_mask` instead of measuring supervision on
the stored FINE mask, because the loader re-shapes both before gathering
(`train_commander_bc_v2.py:104-117`) -- a target standing on an impassable fine
pixel still gets a gradient when its 8x8 block is legal, so the fine reading
UNDERSTATES supervision.  Both are printed; the gate uses as-loaded:

| corpus | target_cell fine-exact | target_cell as-loaded (gate) | mean legal cols fine→coarse |
| --- | --- | --- | --- |
| bc3 | 145 / distinct 1 | 145 / distinct 1 **FAIL** | 1338.6 → 37.4 |
| bc3c | 1874 / distinct 571 | **2031 / distinct 58 PASS** | 1338.6 → 37.4 |

Ruling: gate on as-loaded — it is the set of rows that actually receive gradient,
and a gate that judges a different tensor than the trainer trains on will one day
block a good corpus or bless a bad one.  `Ruling consequence worth reading twice:
the cell head's real task is "1 of 37 legal blocks, 58 distinct targets in the
whole corpus", i.e. a 64x64 coarse-grid classification.  Any future claim of the
form "the target head cannot localise" must say coarse/fine first; it is no longer
evidence about fine aim.  Selftest re-run green (`TEST_GATES_OK n=4`), fail counts
unchanged (bc3=6, bc3c=5), so no threshold moved with the definition.

Task 3 / #88 CARD A/B VERDICT (2026-10-23 23:45Z, `runs/_card_repeat.out.log`,
failures=0, 3 seeds × 2 arms, bc3c, `--no-balance`, 20 epochs, P5 recipe):

| column | arm A card-less | arm B carded | Δ | pre-registered bar | result |
| --- | --- | --- | --- | --- | --- |
| `pred PRODUCE` (in-corpus) | 0.163 ±0.050 (0.138–0.188) | 0.169 ±0.020 (0.161–0.181) | **+0.006** | ≥ A + 0.05 | **FAIL** |
| `top1_item_id` (in-corpus) | 0.556 ±0.077 (0.512–0.589) | 0.602 ±0.084 (0.565–0.649) | +0.046 | ≥ A − 0.02 | PASS |
| `top1_item_id` (held-out) | 0.274 ±0.067 | 0.337 ±0.133 | +0.063 | (not a gate column) | — |
| `top1_mode` (in-corpus) | 0.766 ±0.031 | 0.759 ±0.020 | −0.007 | (not a gate column) | — |
| P5 ref | produce 0.102 / item 0.623 / held 0.244 | | | | |

`Ruling: the gate is conjunctive, so this is a FAIL and the card is NOT adopted as
a fix — I do not tune the bar, do not re-anchor on the held-out item column
(+0.063 is the tempting number and it is not what was registered), and do not
claim PRODUCE progress from `+0.006`, which is inside arm A's own seed spread
(A max 0.188 > B min 0.161).`  `Ruling: two honest caveats stay on the negative
too — (a) per I-3 the arms do not share init weights, so only the mean±spread is
comparable, and the spread here is larger than the effect; (b) the corpus was
bc3c, whose mode column contains 0 NOOP rows, so this is a test of "does the card
move PRODUCE on wait-free data", not on the distribution we actually want.`

`Ruling consequence: the card code stays merged (it is inert at init and cost
nothing on mode/group/queue), but no route step may claim rule knowledge in the
observation as a win.  The load-bearing next step is #66/bc4 -- a clean corpus --
and the bottleneck named by memory (economy + army idling), not the encoder.`

Second finding from the same eval, measured but not yet explained: with cell
supervision present (2031 rows, 58 distinct, 37.4 legal cols) the in-corpus
`top1_target_cell` is still **0.006** (p5_ref 0.004).  "That head has no labels"
is now refuted, so a future attribution may not reuse it -- but 0.006 over all
4090 rows is ~1.2% over the supervised subset, which needs its own measurement
before any claim.

bc4 wave A incident (2026-10-23 00:05Z): the batch launched with four arms but
only env1 ever collected.  `runs/_instance_guard.py` treated **any** live
`dagger_commander` python as busy-for-every-instance (that rule exists for the
single-instance env127 harness), so env2/3/5 each saw their sibling arms' harness
processes and stopped at `GUARD_BUSY ep=2` (counts 2/1/3).  A safety check added
this session to stop double-drivers silently forbade the legitimate 4-instance
parallel batch: the batch ran at 1/4 capacity and would have "safely" merged an
under-sized corpus and printed a real BLOCKED for the wrong reason.
Fix lives in `runs/` (not `env/`), so the read-only-during-batch rule holds: the
harness branch scopes by the `--instance` token (`harness_instance()`), and a
harness that names no instance still counts globally.  Verified live rather than
by reading code -- with env1 mid-episode: `--instance env1` -> `GUARD_BUSY
count=3` (own gamemd + own harness + own tunnel 50001), `--instance env2`/`env3`
-> `GUARD_FREE`.
`Ruling: keep the unscoped-harness case global; env127 relay-stealing protection
is worth more than the convenience, and the collector names its instance anyway.`
`Ruling: wave A's own merge is provisional (it merges whatever ep files exist when
env1 ends, will likely fail `rows`, prints BLOCKED).  Judge #66 only from the merge
that runs last, i.e. after `episode_npz_count=16`; check the npz mtime before
believing any gate line.`
Wave B = `runs/_collect_bc4b.sh`: same TAG/recipe/merge glob, five pinned md5s
re-checked (all PINNED), and the `gamemd_before=0` abort replaced by the
per-instance guard because env1 is legitimately alive.  Four arms live at
00:05Z (4 gamemd; env1 step 4500, env2 914, env3 720, env5 700).
