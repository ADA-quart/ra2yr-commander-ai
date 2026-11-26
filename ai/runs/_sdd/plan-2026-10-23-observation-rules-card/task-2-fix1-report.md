# Task 2 fix round R1 report — card normalisation + additive head + re-registered gate

Run: 2026-10-23, controller-driven fix round on Task 2 (#88) of
`ai/docs/plan-2026-10-23-observation-rules-card.md`. Interpreter for every command:
`C:\Users\Alpha\.conda\envs\ra2ai\python.exe`. Offline only; no engine, no batch.

**Status: DONE — both defects fixed, tests green, old checkpoints/corpus untouched; the
re-registered gate FAILED on both criteria. Card does not ship.**

Controller ruling recorded verbatim (from the fix instruction): the 200-step gate was
unreachable at any architecture and was re-registered at the P5 budget with the gate's
substance (PRODUCE lift, no in-corpus item regression) unchanged.
Re-registered pass bar: arm B `pred PRODUCE >= arm A + 0.05` AND arm B in-corpus
`top1_item_id >= arm A - 0.02`, arms paired at the `runs/p5_train.log` recipe
(bc3c, `--no-balance`, 20 epochs, lr 1e-4, batch 8 — the trainer defaults).

---

## 1. Defect 1 — card columns normalised into [0,1] (builder-side)

`runs/_rules_obs_build.py` now emits `column = clip(offset + raw/scale, 0, 1)` and writes
`scales`/`offsets`/`norm` arrays into the npz so the mapping is reproducible from the file.
Per-column references (chosen from the measured extremes of the pre-fix card, kept at
`runs/_fix2_type_features_prev.npz`; all printed by the builder):

| column | mode | scale (raw units) | rationale (measured raw max over the 549 known rows) |
|---|---|---|---|
| cost | pos | 5000 | raw max 5000 |
| range | centred | 50 | raw −2..25; −1 sentinel → 0.48, 0 → 0.50 |
| minimum_range | centred | 16 | raw 0..8; −1 sentinel → 0.4375 |
| damage | pos | 5000 | raw max 5000 (the 41.67 was 5000/120) |
| cooldown | pos | 20 | raw max 20 |
| burst | pos | 2 | raw 1..2 |
| speed | pos | 1 | raw max 0.78125 |
| sight | pos | 12 | raw max 12 |
| max_hp | pos | 6000 | raw max 6000 |
| build_time | pos | 50 | raw max ~50 |
| tech_level | centred | 30 | raw −1..15 |
| armor_id | centred | 20 | raw −1..10 |
| power | centred | 4000 | controller formula `clip(0.5 + x/20)` on the old /200 column == `clip(0.5 + raw/4000)`; raw −200..2000 |
| storage | pos | 200 | raw max 200 |
| is_building / harvester / refinery / powered | pos | 1 | stay exactly 0/1 |
| verse_0..verse_10 (11 cols) | pos | 4 (shared) | observed max multiplier 4.0 → exactly 1.0; min 0, no negatives to collide |

Centred columns map raw 0 (and "absent/not-a-number") to the neutral 0.5; positive columns
map absent to 0. Unknown ids are never written, so their rows stay exactly zero.

Regenerated: `runs/type_features.npz`, md5 `04cf3d8d3d8123bce88555edab2f5ae7`
(pre-fix was `4f261603aae736858f9eebc4424df0fd`). Build command (idname sources matter —
the default `--idname runs/_idname_recovered.json` only names 18 ids; `_idname_full.json`
is the 561-entry catalog that yields the 549 known rows):

```
python runs/_rules_obs_build.py --idname runs/_idname_full.json \
    --idname runs/_idname_recovered.json --out runs/type_features.npz
```

Verification (measured, not asserted by construction):
- all 29 columns of the 549 known rows inside [0,1]: `range_check=ok[0,1]`, min 0.0000 max 1.0000;
- the 475 unknown rows exactly zero with `known=False`, known-set identical to the old file;
- the rescale actually happened: `damage |new−old|` max 40.67 (mean 0.255 over known rows),
  `power |new−old|` max 9.0, whole-matrix max 40.67 — not ~0;
- corpus coverage unchanged: legal ids 56/56, entity ids 56/56, label ids 18/18 `known`.

## 2. Defect 2 — the card is now ADDITIVE, not a head replacement

`env/commander_policy_v2.py`:
- `heads["item_id"] = nn.Linear(hidden, 1024)` kept in BOTH arms (no more `del`);
- `logits["item_id"] = heads.item_id(h) + item_ctx(h) @ rule_card.T + item_bias`;
- `item_ctx` weight **and** bias zero-initialised (`nn.init.zeros_`), so at init the card term
  adds exactly 0 and the carded model's item logits equal `heads.item_id(h)` — a warm start
  from any card-less checkpoint (e.g. P5) is undisturbed; `item_ctx` is still learnable
  (its gradient is `card.T @ δ`, non-zero even at zero weight). `item_bias` kept (existing
  code had it) and remains zero-init.
- Entity-encoder card concat (`ENTITY_DIM + 29`) and `_type_index` unchanged; `forward()`
  signature unchanged.

`rule_card_known` — controller asked: consume it or delete it. The concrete meaning proposed
("pad and unknown rows stay exactly zero") was **verified to hold already**: the builder never
writes an unknown row, and `load_rule_card()` raises if any `known=False` row carries values.
Nothing else consumed the buffer, so per the ruling it was **deleted**: no buffer on the model,
`build_policy` ignores a legacy `rule_card_known` checkpoint key, the BC payload and the PPO
save path stop writing it (the BC log line still prints `known=549/1024` from the npz mask).

## 3. TDD (red before green, measured)

`env/test_rule_card.py` extended first; run against the old code it failed exactly on the two
defects:

```
TEST_RULE_CARD type_index             ok
TEST_RULE_CARD_FAIL card_in_graph          rule_card_known-still-model-state
TEST_RULE_CARD_FAIL card_in_graph          heads.item_id-missing-with-card
TEST_RULE_CARD_FAIL card_in_graph          item_ctx-not-zero-initialised max=6.250e-02
TEST_RULE_CARD card_in_graph          FAIL
TEST_RULE_CARD cardless_isomorphism   ok
TEST_RULE_CARD_FAIL ckpt_roundtrip         card-out-of-range min=-1.0000 max=41.6667
TEST_RULE_CARD_FAIL ckpt_roundtrip         legacy-known-key-resurrected-as-buffer
TEST_RULE_CARD ckpt_roundtrip         FAIL
```

New pinned assertions: with a card, `heads.item_id` exists at shape (1024, 256); `item_ctx`
and `item_bias` exactly zero at init; via a `trunk` forward hook
`|logits["item_id"] − heads.item_id(h)|.max() <= 1e-6` at init; carded `state_dict()` carries
no `rule_card_known`; the card-less isomorphism group still passes unchanged; the real npz has
all known rows inside [0,1] and unknown rows exactly zero; a legacy `rule_card_known` key in a
checkpoint is ignored, not resurrected. Final green:

```
TEST_RULE_CARD_OK groups=4
```

## 4. Regression battery (all exit 0)

```
env/test_rule_card.py                TEST_RULE_CARD_OK groups=4
env/_commander_policy_v2_test.py     COMMANDER_POLICY_V2_OK 8 cell_logits 4096
env/test_obs_fairness.py             TEST_FAIRNESS_OK n=4
env/test_dagger_labels.py            TEST_DAGGER_LABEL_OK n=8
runs/_fair_check_corpus.py bc3       FAIR_CHECK_UNAVAILABLE npz=...commander_bc3.npz  (expected, v4 column absent in bc3)
py_compile (6 touched + 5 call-site files)  PY_COMPILE_OK
runs/commander_p5.pt load            {'resized': [], 'fresh': [], 'unexpected': []}
env/_bc_parity_check.py bc3c/p5      ran as before
```

`runs/commander_p5.pt` re-scored through the new code path reproduces the deployed baseline
exactly: in-corpus top1_mode 0.760 / item 0.623 / pred PRODUCE 0.102; held-out item 0.244.
Legacy `runs/abl/bc_card20.pt` (previous round's superseded replace-head architecture) still
loads but reports `fresh: heads.item_id.weight/bias, unexpected: rule_card_known` — expected:
its item logits lived in the bilinear term; that checkpoint is a discarded diagnostic, and the
warm-start guarantee is for card-less checkpoints (p5 verified empty-report).

## 5. Re-measurement at the P5 budget (the gate)

Recipe (from `runs/p5_train.log` header): `--data runs/commander_bc3c.npz --no-balance
--epochs 20` at trainer defaults (lr 1e-4, batch 8, cuda); ~11 min per arm.

```
arm A: train_commander_bc_v2.py ... --out runs/_fix2_armA.pt --rule-card none
arm B: train_commander_bc_v2.py ... --out runs/_fix2_armB.pt --rule-card runs/type_features.npz
       (B log: COMMANDER_V2_BC_RULE_CARD source=runs/type_features.npz dim=29 known=549/1024)
scoring: runs/_abl_eval.py --model A=... --model B=... --model p5=...
         --val in-corpus=runs/commander_bc3c.npz --val held-out=runs/abl/val_c4.npz   -> runs/_fix2_eval.log
```

| metric (masked argmax) | A card-less | B carded | B − A | P5 (deployed baseline) |
|---|---|---|---|---|
| in-corpus `pred PRODUCE` | **0.129** | **0.122** | **−0.007** | 0.102 |
| in-corpus `top1_item_id` | **0.496** | **0.435** | **−0.061** | 0.623 |
| in-corpus `top1_mode` | 0.727 | 0.731 | +0.004 | 0.760 |
| in-corpus collapse | 0.639 | 0.660 | — | 0.651 |
| in-corpus `ce_item_id` | 1.906 | 1.937 | +0.031 | 1.590 |
| held-out `top1_item_id` | **0.311** | **0.322** | **+0.011** | 0.244 |
| held-out `pred PRODUCE` | 0.079 | 0.011 | −0.068 | 0.034 |
| held-out `top1_mode` | 0.719 | 0.685 | −0.034 | 0.713 |

In-corpus label mix (both tiers identical for both arms): `label={'ATTACK': 0.529, 'PRODUCE':
0.262, 'BUILD': 0.173, 'SCOUT': 0.035, 'DEPLOY': 0.0}`; A `pred={'ATTACK': 0.639, 'BUILD': 0.188,
'PRODUCE': 0.129, 'SCOUT': 0.045}`, B `pred={'ATTACK': 0.66, 'BUILD': 0.173, 'PRODUCE': 0.122,
'SCOUT': 0.045}`; held-out A `pred={'ATTACK': 0.635, 'BUILD': 0.287, 'PRODUCE': 0.079}`,
B `pred={'ATTACK': 0.702, 'BUILD': 0.287, 'PRODUCE': 0.011}`.

**Verdict: GATE FAILED on both criteria.**
`0.122 < 0.129 + 0.05` and `0.435 < 0.496 − 0.02`. Per the instruction: numbers reported,
threshold not tuned, no engine batch, no victory claimed on the +0.011 held-out item column.

Reading (for the next design pass, not as an excuse for the gate): with the additive head and a
[0,1] card the bilinear term no longer *hurts* in-corpus item the way the replace-head version
did at the same budget (card20: 0.442 vs P5-era 0.623), but it also buys almost nothing — the
card's held-out edge shrank from +0.145 (0.389 vs 0.244, replace-head, raw card) to +0.011
(0.322 vs 0.311, additive, normalised card). Two confounds to note: (a) single seed — the
trainer still has no `--seed` (Task 3 pending), and the card-less control re-trained under the
current code lands well below the deployed P5 itself (item 0.496 vs 0.623, PRODUCE 0.129 vs
0.102, mode 0.727 vs 0.760), so run-to-run variance at n=4090 is on the order of the ±0.06
deltas the gate is judging; (b) both arms agree on loss curves (`item_id` train CE ~1.9 vs
P5's logged 1.63) — the whole corpus regime is noisier than the historical checkpoint suggests.
Any follow-up attempt should wait for Task 3's repeats or fail on noise again.

## 6. Files changed (md5 after the edit)

| md5 | file | change |
|---|---|---|
| `eb68212ee70ccec10eba6aec70ff4f48` | `env/commander_policy_v2.py` | additive item head, zero-init `item_ctx`, `rule_card_known` buffer deleted, `build_policy` ignores legacy key |
| `61f22aa4994d9c7089908dd955c20907` | `env/train_commander_bc_v2.py` | constructor without known; payload stops writing `rule_card_known` (npz mask still logs) |
| `4b0e0fbde9d5d9ab920ce677ea2e9b96` | `env/train_commander_ppo_v2.py` | PPO save drops `rule_card_known` |
| `87e790a67ecb3648a4c1d09d40c4363d` | `env/test_rule_card.py` | additive/init-identity/range/legacy-key assertions (§3) |
| `0f5e9108f2c030e9c73c0adae25b2a16` | `runs/_rules_obs_build.py` | per-column [0,1] normalisation, `scales`/`offsets`/`norm` into npz, stats + refs printed |
| `7444ad68cbd3fae00edf56f2abaecfc4` | `runs/_smoke_card.py` | gate re-registered as the paired delta rule (produce-delta ≥ +0.05, item-delta ≥ −0.02) |
| `04cf3d8d3d8123bce88555edab2f5ae7` | `runs/type_features.npz` | regenerated normalised card |

Not touched: `env/commander_observation.py` (`f3c3aba0e7a9081f7a42bedab37e0a0f`, `OBS_VERSION = 4`
owned there), `masked_logits_v2`, `load_model_state`, `CommanderBCDatasetV2`, all other call sites.

New outputs: `runs/_fix2_armA.pt/.log`, `runs/_fix2_armB.pt/.log`, `runs/_fix2_eval.log`,
`runs/_fix2_type_features_prev.npz` (pre-fix card backup).

## 7. Deviations & caveats

1. `runs/_smoke_card.py`'s absolute gate (PRODUCE ≥ 0.18 / item ≥ 0.62 at 200 steps) was the
   flagged plan defect; it now applies the re-registered paired delta rule. Its 200-step smoke
   sanity checks (loss fell, top1_mode ≥ 0.5) are unchanged.
2. The builder's *documented default* regeneration command now names both idname files; using
   only `runs/_idname_recovered.json` silently produces an 18-row card (I hit this and re-ran).
3. Card-less control re-trained under current code ≠ historical P5 (single seed, no `--seed`
   yet): the gate verdict uses only the paired A/B numbers, but the ±0.06 run variance is the
   same order as the deltas measured; Task 3 repeats are a prerequisite for any future
   card-vs-no-card claim.
4. `env/commander_policy_v2.py` carded checkpoints written *before this round* (replace-head
   design: `runs/abl/bc_card20.pt`, old `runs/_smoke_card.pt`) are architecturally superseded;
   they load but with `fresh` flat-head weights. Card-less checkpoints are unaffected.
5. Offline only, no engine launched: `runs/_instance_guard.py --instance env127` ->
   `GUARD_FREE instance=env127 tunnel=50127` (verified once at the end). Read-only files after
   every run: bc3 `b4f8e6a31494c67931939811668356bb`, bc3c `3e245b9e1a6b05eec7f839b2a5f98223`,
   p5 `00d613368a48dd9b1e37d6c6d4a41222`. No `allow_pickle=True` anywhere in the new code.
