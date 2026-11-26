# RA2 LAN Opponent Route — 2026-10-22 (rev 5)

## Decision

The target is a **fair learned LAN opponent**, not a co-op companion and not
an end-to-end pixel/action research agent.

The old single-head 12-action policy is now a **legacy baseline**:

```text
NOOP / BUILD_* / TRAIN_* / ATTACK / DEFEND / SCOUT / HOLD
```

It is useful for smoke tests and teacher bootstrapping, but it cannot express
which units go where, which target is attacked, which queue produces which
item, or simultaneous multi-front play.  Do not scale the 10k-per-faction
dataset on this surface.

## Rev 3 review — what the first closed-loop run changed

The Native/fair-observation boundary is working: the adapter ran 300 Native
steps with zero rejects and zero command errors, and the fair view hid
undiscovered enemies.  The first BC and DAgger runs also exposed the next
bottleneck, so the route is corrected again:

| Observation | Conclusion | Route correction |
|---|---|---|
| First balanced BC predicted ATTACK for every deployment step | Teacher-state BC alone is not enough; the learner visits different states | BC is only a warm start; run DAgger before a promotion gate |
| Eval used a different difficulty/handicap than training | Configuration mismatch can falsely look like policy collapse | Eval/record/DAgger must share the exact scenario tuple |
| DEFEND sometimes targeted an impassable building cell | Independent `target_x/target_y` heads cannot encode a joint cell | Add a semantic guard-cell fallback now; move to a joint map-cell head in contract v2 |
| 4,950 samples are almost all ATTACK/DEFEND; `PRODUCE/BUILD/HARVEST/RETURN/SCOUT` are barely learned | A large dataset with two modes does not make a commander | Add a fixed opening/economy skill harness and a mode-coverage curriculum before scaling to 10k |
| Low army chose DEFEND, higher army chose ATTACK/INFANTRY with zero rejects | The policy can be state-dependent, but only in a narrow regime | Gate on multiple scenarios and multiple modes/groups, not one run |
| Commands are emitted every decision step | Short-window command flicker and noisy labels | Add a discrete `repeat/duration` head in contract v2 |

## Rev 4 correction — coverage is not strategy

Rev 3 proved that the bridge, fair view and fixed opening harness can run.
It also showed that clock-cycled coverage labels are harmful as BC targets:
mixing 88 coverage samples into a stable 4,950-sample policy made the
low-army checkpoint choose ATTACK.  The correction is to make labels
**state-conditioned** and to implement the v2 action surface before scaling:

- keep `commander_bc_f0_dagger1_v2.pt` as the stable diagnostic checkpoint;
- treat coverage shards as mask/executor tests, not promotion data;
- use `Scenario` labels (low-army defend, visible-enemy attack, no-enemy
  harvest, loaded return, base threat, produce/build, scout);
- implement contract v2 before collecting the 10k formal dataset;
- gate on per-scenario correctness and held-out scenarios, not aggregate
  mode counts.

## Rev 5 correction — label provenance is the gate

Rev 4 assumed the recorder's labels describe behaviour that happened.  Three
findings on 2026-10-21/22 break that assumption, so the P2/P3 rows in the
10-19 status table now mean "the loop closes", not "the labels are evidence":

- **Harvesters take no commands.**  A harvester self-cycles with zero orders
  (a purchased one too: it leaves production on mission 5→10 and harvests by
  itself).  So `HARVEST`, `RETURN` and any group order that includes a miner
  is not a useful action but an economy freeze, and the execution layer now
  drops miner slots for every `GroupMode` including `SLOT`
  (`native_commander_adapter.py`, `_select_units`).  Two of the rev-4
  `Scenario` labels — *no-enemy harvest* and *loaded return* — are therefore
  **void as training semantics**; `commander_v2_harvest_test.npz` is a format
  test only.  `commander_fix1.npz` still carries 4 stale HARVEST labels
  (4/3698 = 0.1%), accepted rather than re-mined.
- **`ok` is not "landed".**  The landing ladder is
  `ok < commands>0 < bank falls + limbo row`, and building placement only
  works over gRPC **on `RA2Env`'s own loop** (cross-loop either raises on the
  queue or times out silently, and BUILD never completes).  Consequence: the
  survival figures quoted in rev 3/rev 4 status rows (476 / 754 / 1025 steps)
  contain commands that never landed and are **not comparable across masks** —
  they cannot be cited as gate evidence.
- **Target choice is not the bottleneck.**  Three successive attack gates —
  local-superiority pockets (`ASSAULT_CELLS=14`, `STRUCTURE_CELLS=7`), a value
  floor (`ATTACK_MIN_VALUE=200`, killing the 360 `Cost=0` prop rows), and a
  prize/pocket trade floor (`ATTACK_PRIZE_RATIO=0.5`) — all demonstrably fire
  in the logs (target25: `bad_trade=0/115`, `trade_min=0.50`) and none moves
  the outcome: 4 arms, 0 wins, `bld_drop=0`, the best arm's `hp_drop` 344,
  home base razed at 1497–2048 decisions.  The dead arms spent 30/31, 32/32
  and 19/19 of their attacks on isolated `war_miner`s whose pocket is their own
  1400 credits; the one arm that reached 2450 with its base standing attacked
  `soviet_shipyard` ×21 and had bought 35 miners + 83 Grizzlies against the
  dead arms' 10–11.  **Opening the attack gate ≠ breaking out**, and a fourth
  gate on `_attack_target` is explicitly out of scope: the teacher is frozen
  (user decision 2026-10-22) and the bottleneck is economy plus an army that
  idles 16–17 cells out — neither attacking nor defending.

Rule knowledge is also confirmed to stay outside the tensor: the readers of
`env/tensor_rules.full.json` (generated 2026-10-22 17:16 by
`env/extract_rules.py`) are `commander_teacher.py`, the oracles and the offline
tests — `commander_observation.py` and `fair_observation.py` carry no
cost/range/damage/armor field at all.  Cost, range, damage and armour currently
reach the policy only through the mask and through labels.

`env/builtin_ai.py` remains a reference table, not a teacher: nothing imports it
(only a comment at `ra2_env.py:178` cites it as the prior source), and the two
misread keys found in it today (`AutocreateTime` = average game minutes between
autocreate teams, `WarRatio` = war factories as a share of the base) are fixed
there.  The prior-table口径 is already nailed in `ai/docs/ai-prior-table.md` §0:
of 144 `AI*` assignment lines, **104 are per-unit script markers**
(`AIBasePlanningSide` 53 + `AIBuildThis` 51) and only 40 are real global or
semi-global knobs.

## Methodology reference — GameScaling (external, 2026-10-22)

Read from the two sources, not from memory: `THUSI-Lab/GameScaling` and arXiv
2610.28698v1.  Continued pre-training of Qwen3.5 **0.8B / 2B / 9B / 27B**
backbones on pixel→keyboard/mouse, emitting the events of a **200 ms** window
per forward pass, over **50–1,600 h** of gameplay in Minecraft/Doom-style
virtual worlds; released as checkpoints plus an inference client under
**Apache-2.0 with no training code** (the arXiv page's own licence field reads
CC BY-NC-SA 4.0, so weight usage needs the Hugging Face repo licence checked
separately from the code licence).

It is recorded here as **measurement methodology, not as a route change**.  A
pixel→keyboard/mouse agent would discard exactly what rev 5 just gated: the P0
action contract, the checkable mask, and the landing ladder (`ok < commands>0 <
bank/limbo`).  Fairness is the one thing pixels give for free — a screen cannot
show unexplored terrain — but it is fairness by construction rather than by
inspection, whereas `fair_observation.py` and `entity_mask` are auditable.  And
a 27B forward pass every 200 ms does not coexist with four parallel instances
that already run at ~1500 decisions / 241 s.  The mechanism it contributes also
already exists on our side: predicting a short *window* of future actions in one
forward pass is precisely contract-v2's `repeat` head (1/4/8/16 decisions), on
structured state instead of frames.

Three points we do adopt, each tied to an existing gate:

1. **Axes are measured separately.**  It reports data volume, data diversity and
   model size as three axes, with in-corpus play improving on volume, diversity
   buying transfer to *nearby* worlds, and — under single-world training — larger
   models not helping and sometimes hurting distant worlds.  Our prior is 5,792
   samples, far before any knee, so "swap in a bigger backbone" is the one move
   this evidence forbids; it keeps #88 (rules into the observation) ahead of any
   capacity discussion, and P5 behind both.
2. **bc3 carries two tiers, or the axes stay unmeasurable.**  One tier is
   same-build volume (one `libra2yrcpp.dll` md5, one map, `AIDifficulty=0`); the
   other is a diversity tier (map × faction × difficulty).  Collecting only the
   first leaves every later P5 result attributable to neither axis.
3. **Funnel accounting.**  Data is reported in hours with raw→usable→train
   counts.  Our batches state decisions and seconds for the same reason — the
   rev-5 evidence standard requires the denominator, not just the sample count.

## Literature anchors — imitation learning (external, 2026-10-23)

Verified at id level against arXiv before being written here, and each entry
names the measured number it speaks to.  Title-level hits are marked as such: an
unread paper is not evidence and may not be used to justify a task.

| Anchor | Our number it maps to | What it changed |
|---|---|---|
| Data scaling laws in IL for robotic manipulation — [arXiv 2410.18647](https://arxiv.org/abs/2410.18647) (Lin et al. 2024) | bc3 volume curve flat from 500 → 4,090 samples at fixed diversity (2 maps × 1 difficulty × 1 opening) | Rewrote the attribution.  Per-env demo counts saturating is the expected shape, so "imitation has plateaued" is withdrawn as a conclusion and the **diversity** axis (`runs/_ablation.sh` Phase B/C, criterion #220) becomes the primary measurement instead of more episodes. |
| Horizon in imitation learning — [arXiv 2407.15007](https://arxiv.org/abs/2407.15007) (Foster / Block / Misra) | the acceptance target is 6,000+ decisions, plus the ~3 h continuous match (#63) | No task.  It is the standing objection to "resume PPO early to buy wins": BC's error grows with exactly the horizon we are graded on. |
| Quantile filtered IL — [arXiv 2112.00950](https://arxiv.org/abs/2112.00950) (Brandfonbrener et al.); abstract verbatim: *"The choice of quantile provides a natural hyperparameter to trade off bias and variance of the improvement step."* | bc3 verdicts are **15/15 loss**, so `--win-only` is empty and `--drop-died` / `--min-return` carry no signal | Outcome filtering stays behind a real outcome column: `episode_outcome` is written by the recorder ([plan Task 1](plan-2026-10-23-recorder-labels-diversity.md)) but is **not used to filter** until wins exist. |
| Asymmetric actor–critic — [arXiv 1710.06542](https://arxiv.org/abs/1710.06542) (Pinto et al. 2017), [2208.02376](https://arxiv.org/abs/2208.02376) (Yue et al. 2022), [2501.19116](https://arxiv.org/abs/2501.19116) (Lambrechts et al. 2025) | the planned PPO critic reads privileged state the actor does not see | **标题命中，正文未读.**  Recorded only as the reason #60 carries a pre-check ("is a privileged critic legitimate under our observability split") before any PPO run resumes. |

Not adopted, with the reason stated so the decision is auditable: pointer /
candidate-set action heads over the legal slot and cell sets.  `label_target_cell`
has exactly **one distinct value** in `runs/commander_bc3.npz` (145 rows, all fine
cell 7231, all `reason=dagger:scout-visible-map`), so no head parameterisation can
learn from it; the fix is the label (plan Task 2) and the interim measurement is
masked top-5 plus a distinct-value count (plan Task 3).  Uncertainty-weighted
resampling in place of inverse-frequency is also deferred: `--no-balance` alone
moved masked TOP1(mode) from 0.002 to 0.550, so the balancing recipe — not the
weighting scheme — was the binding constraint.

Retracted citations, kept in the record rather than deleted: *"Pol et al., Minding
the Gaps"* and *"Sanketi et al., Filtered Behavior Cloning (ICML 2025)"* returned
zero hits across arXiv / Crossref / OpenReview / Semantic Scholar (2026-10-22), and
a 2026-10-23 re-check of `ti:"Minding the Gap"` returned 15 hits, none of them
imitation learning.  A third claim — that imitation bootstrapped RL
([arXiv 2311.02198](https://arxiv.org/abs/2311.02198)) *shows* advantage filtering
losing mode coverage — was asked against that paper's abstract on 2026-10-23 and
the abstract does not say it, so the claim is void.  Consequence for this
document: from today, any citation quoted here must carry an id that was fetched,
not remembered.

## Architecture

```text
own-side Native state (visibility-filtered)
        ↓
entity observation + spatial grid + faction/phase context
        ↓
hierarchical commander policy
  mode · group · unit slot · target cell/object · production item · queue
        ↓
Native executor: pathing, movement, combat, placement, harvesting
        ↓
original gamemd process
```

The opponent runs as its own LAN player process.  It must not read the
human's process memory, see through fog, or use resource cheats.

## Action contract

See `ai/env/commander_contract.py`.

**Eight heads**:

```text
mode: NOOP, MOVE, ATTACK, DEFEND, HARVEST, RETURN,
      PRODUCE, BUILD, SCOUT, RETREAT
group: ALL, INFANTRY, VEHICLES, SLOT
unit_slot / target_slot / target_x / target_y
item_id
queue: ANY, BUILDING, INFANTRY, VEHICLE, AIRCRAFT
```

`group=SLOT` uses `unit_slot` as a stable snapshot slot, never a native
pointer.  `target_slot` is the attack target and is deliberately separate
from `unit_slot`.  The adapter must resolve both against the same snapshot
generation and mask stale slots before sampling.

`target_x` and `target_y` are independent categorical heads, so the mask can
enforce bounds but cannot encode a blocked `(x,y)` pair.  The adapter checks
the joint cell at dispatch and rejects an invalid pair; if that rejection is
material, the next contract revision should use one joint map-cell head.

**Contract v2 is implemented as a compatibility surface:**
`ai/env/commander_contract_v2.py` replaces the independent target axes with
one joint map-cell head, adds `action_repeat` bins (1/4/8/16 steps), and
keeps `unit_slot`, `item_id` and `queue` masked.  The adapter facade
`NativeCommanderAdapterV2` translates it to the existing Native executor.
The present v1 contract remains the stable diagnostic bridge; the policy
and formal dataset must move to v2 before the 10k gate.

The Native executor owns pathfinding, collision, weapons, placement,
harvesting, and most micro.  The policy decides intent and target, not
individual path steps.  This keeps the original engine as the authoritative
world model instead of replacing it with a learned approximation.

## Training route

The order below is a set of **hard gates**, not a menu.  A later stage does
not start because its code exists; it starts because the previous stage
produced evidence in the same Native build used for deployment.

1. **Executor contract and masks (P0)**
   - implement `NativeCommanderAdapter` for all 8 heads;
   - resolve slots only against the snapshot generation that produced them;
   - add per-head masks for legality, visibility, passability, affordability,
     factory and queue state;
   - a 300-step Native smoke must finish with no crash, no stuck game and
     adapter fallback below 2%.

2. **Fair observation (P1)**
   - add `FairObservationView` above FastState;
   - own entities use full own-side attributes;
   - enemies and their buildings enter only after Native discovery/shroud
     rules say they are visible;
   - unexplored map cells, hidden enemy economy and hidden queues never enter
     the policy tensor;
   - teacher labels may use a privileged view for analysis, but that tensor
     must not be reused as policy input.

3. **Rule/teacher and replay recorder (P2)**
   - first build a fixed **opening/economy skill harness** (MCV deploy,
     power/refinery/barracks/factory, harvester loop); the learned commander
     starts from a valid base rather than learning the opening from scratch;
   - build a deterministic opening/economy/scout/defend/attack teacher;
   - record `CommanderAction` labels and the exact mask at each decision;
   - sample by decision changes, not by fixed wall-clock frames;
   - store faction, map, phase, force count, AI difficulty, result and
     visibility metadata;
   - split train/validation by map and opponent to avoid same-game leakage.
   - mode coverage before scaling: at least 100 legal samples each for
     MOVE, ATTACK, DEFEND, HARVEST, RETURN, PRODUCE, BUILD and SCOUT, with
     at least two non-ALL groups represented.

   2k transitions are only a pipeline PoC.  They are not enough to claim
   strength and are not the basis for a long PPO run.

4. **BC warm start for faction 0 (P3)**
   - 2k-5k stratified, class-balanced transitions are enough to bootstrap
     DAgger; 10k is the formal dataset target, not a prerequisite for the
     first online correction round;
   - use entity + spatial encoders and faction/phase context;
   - apply masks in the BC loss as well as at sampling time;
   - treat a 300-step Native replay as a diagnostic here, not as the final
     promotion gate.

   If BC still collapses to HOLD/DEFEND, fix the data, masks and target
   resolution before touching PPO.

5. **DAgger (P4)**
   - run the learner in Native and query the teacher on the learner's
     **visible** state;
   - collect corrections for opening, under-attack, base trade, target loss,
     low economy and multi-front situations;
   - eliminate stale-target and stale-slot errors before PPO;
   - require non-degrading Native replay after each correction round.
   - promotion gate: multiple modes/groups selected across matched scenarios,
     zero stale-slot errors and no single-mode collapse.

6. **Residual PPO (P5)**
   - freeze the BC trunk or use a small bounded residual head;
   - use BC KL anchor, entropy floor and masked log-probabilities;
   - reward primarily win/loss plus base, army and economy events, not
     per-step idle penalties;
   - a 3-update Native gate must be non-degrading before any long run;
   - log `kl`, `ent`, invalid actions, adapter fallback and episode length.

7. **Curriculum and league (P6)**
   - only after faction 0 passes, expand the remaining factions toward
     10k/faction (about 100k transitions for 10 factions);
   - start with fixed map/difficulty, then rotate 2-3 maps, then held-out
     maps;
   - difficulty order is the measured `2 (mild) -> 1 -> 0 (harsh)`;
   - train against built-in AI, historical snapshots, the teacher and finally
     the human;
   - keep stable checkpoints and roll back on regression.

8. **LAN release**
   - run the opponent as a normal LAN player process;
   - use the same DLL, rules, map files and observation contract as training;
   - verify start, play, restart and terminate without leaking processes;
   - report win rate, survival time, invalid commands and crash count, not
     just `ret_mean`.

## Why this route

The 2026 OpenRA-Bot project independently converged on the same boundary:
after BC and residual PPO, its fixed four-goal development action surface
stopped improving.  Its own next step is a new action/observation surface,
not more PPO on the old one.

- https://github.com/sharedcare/OpenRA-Bot/blob/main/README.md#L192-L194
- https://github.com/sharedcare/OpenRA-Bot/blob/main/README.md#L589-L618

OpenRA-RL shows the value of an asynchronous, high-level interface for LLM
agents, but its Qwen3 baseline also has zero combat score; a fixed executor
and explicit commander layer remain necessary.

- https://huggingface.co/blog/jadetan/openra-rl

ALERT directly targets Red Alert 2 with a commander, a language planner, and
a fixed never-trained skill harness.  That supports the separation between
strategic policy and reliable engine execution.

- https://alert-rts.github.io/

AlphaStar and 2025 hierarchical RTS work point in the same direction:
imitation/replay, entity/spatial encoders, hierarchical action abstraction,
league training, and strong action masking.

- https://deepmind.google/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/
- https://doi.org/10.1007/s40747-025-01895-9

## What changed from rev 1 / rev 2

- The action contract is now **8 heads**; `unit_slot` and `target_slot` are
  separate and both are snapshot-scoped.
- The Native adapter and masks are promoted from a later implementation
  detail to **P0**: no new dataset is collected before the adapter passes a
  Native smoke.
- Fair observation is promoted from a release checklist to **P1**: a policy
  that sees FastState's full enemy state is not a LAN opponent.
- 2k transitions is explicitly a **pipeline PoC**, not a training milestone;
  10k/faction is the first real dataset target.
- Native replay, invalid-action rate and adapter fallback become gates for
  both BC and PPO.
- The old `bc_f0_*` corpus remains legacy/teacher material only and is not
  used as the final dataset for the 8-head contract.
- BC is now a warm start, not a promotion gate; DAgger must correct learner
  states before a Native replay is used as evidence (rev 3).
- Every record/eval/DAgger run must share the same `units/AIPlayers/
  AIDifficulty/handicap` tuple; mismatched scenarios are invalid evidence.
- A fixed opening/economy skill harness and mode-coverage curriculum are
  required before expanding the dataset to 10k or starting residual PPO.
- Contract v2 moves target selection to a joint map-cell head and adds a
  command duration/repeat bin; the current 8-head contract is a bridge.

## Hard gates

Do not expand to 10 factions until faction 0 passes all of these in the
deployment Native build:

- 8-head action contract and per-head masks are present;
- v2 joint map-cell/repeat contract and adapter pass offline checks;
- `NativeCommanderAdapter` passes a 300-step smoke with fallback < 2%;
- fair observation has no hidden enemy or unexplored-cell input;
- 10k stratified/class-balanced transitions for the first faction, with
  mode coverage from all eight modes and at least two non-ALL groups;
- fixed opening/economy harness is running the first three minutes without
  policy intervention;
- scenario-conditioned labels cover defend/attack/produce/build/scout and pass
  held-out-scenario checks (rev 5: `harvest`/`return` are **removed from this
  list** — harvesters are uncommandable, so those labels can only ever be a
  mask/executor test);
- Native replay across at least two matched scenarios with no stale target,
  no target drift and no single-mode collapse;
- at least two non-degrading DAgger rounds;
- 3-update residual PPO is non-degrading and logs KL/entropy/fallback;
- LAN process can start, play, restart and terminate cleanly.

Rev 5 adds four gates that must close **before** P5 is unblocked, because the
existing list can be satisfied by labels that never described a landed command:

- **Evidence standard**: every gate number is quoted from a run where the
  command ladder was checked (`ok` → `commands>0` → bank falls / limbo row
  clears), and BUILD evidence comes from the gRPC-on-own-loop path.  Numbers
  from pre-ladder runs (survival 476/754/1025 included) are void as evidence
  and may only be cited historically.
- **Rule knowledge in the tensor**: cost/range/damage/armour resolved from
  `env/tensor_rules.full.json` are observable features, not just mask
  predicates and label sources — until then the learner cannot represent "my
  gun outranges their tower", which is the mechanism every siege rule since
  target22 has assumed.
- **Clean corpus**: one re-collected set whose labels come only from the
  diagnosed teacher, contain no `HARVEST`/`RETURN`, carry real
  `episode_outcome` values, and report raw → usable → train counts (no silent
  drops).  Rev 5 adds the two-tier requirement from the GameScaling reference
  (see *Methodology reference*): a same-build volume tier **and** a diversity
  tier (map × faction × `AIDifficulty`), otherwise volume and diversity cannot
  be attributed apart later.  `runs/commander_bc2.npz` (5792 samples, 2026-10-22
  03:42) predates the siege tech chain and all three attack gates (ATTACK 52.8%,
  BUILD 2.7%), and `runs/_collect_bc3.sh` is written but **not launched**.
- **Three-tier validation, reported apart and never averaged.**  Every model
  number is tagged with the tier it came from: **in-corpus** (same map, same
  `AIDifficulty`, same `libra2yrcpp.dll` md5 as training), **near** (a map or a
  difficulty the model was not trained on, but within the collection's axis
  set), and **held-out** (map × difficulty combination never collected).  A
  promotion decision cites all three, and a single number that mixes them is
  void.  This replaces the vague executor口径 that stood in for it
  (`accepted=50 / rejected=0 / commands=4`), which only ever proved the mask
  parses — it is an in-corpus mechanical check, not generalisation evidence, and
  `commander_fix1` passing it while predicting 52.8% ATTACK from 4 HARVEST
  labels is the failure mode this gate exists to catch.

Only after those gates: scale to the remaining factions, then add map/faction
randomization and league opponents.

## Implementation status — 2026-10-19

This is the current truth table; it does not replace the gates above.

| Stage | Status | Evidence |
|---|---|---|
| P0 adapter/mask | ✅ | `ai/env/native_commander_adapter.py`; 300 Native steps, 0 rejects, 38 commands consumed, 0 command errors |
| P1 fair view | ✅ basic | object discovery bits + explored-cell bitmap in the fast bridge; `ai/env/fair_observation.py`; visible targets 49, known cells 462→556 |
| Contract v2 | ✅ offline | `commander_contract_v2.py` + `NativeCommanderAdapterV2`: joint target-cell, 1/4/8/16 repeat bins, masked slots |
| v2 policy/recorder | ✅ offline | `commander_policy_v2.py` spatial cell head + `record_commander_harness.py --contract-v2`; 108-sample v2 smoke has correct 262144-cell mask, but the harvest scenario was unavailable in that match |
| v2 BC trainer | ✅ offline | `train_commander_bc_v2.py` maps 512-cell labels/masks to a 64×64 joint head and trains repeat; 108-sample NOOP smoke saved successfully |
| v2 Native eval | ✅ plumbing | `eval_commander_v2.py` ran 50 Native steps with 0 rejects, but the 1-epoch 108-sample checkpoint selected NOOP; data/strength gate not passed |
| v2 scenario smoke | ⚠️ data gap | 444 v2 samples (DEFEND/ATTACK/BUILD/NOOP); 10-epoch BC target-cell loss 8.2→3.9 but Native eval still NOOP |
| v2 scenario context | ✅ isolation | Adding scenario ids/embedding reduced 10-epoch mode loss 2.21→0.073; evaluation must use the fixed-opening harness (early-game NOOP is out of distribution) |
| v2 obs v3 / harness eval | ✅ basic | Building-count feature was corrected; `commander_bc_v2_scenarios_ctx_v3.pt` gave 50/50 accepted, 0 rejects, DEFEND=14 / NOOP=36 in the fixed-opening low-army harness |
| P2 teacher/recorder | ✅ 2k PoC + coverage | `commander_teacher.py`, `record_commander.py`, `commander_observation.py`, `collect_commander_batch.py`, `record_commander_harness.py`; 4650 combat samples + 88 harness coverage samples (8/8 modes), candidate set 5038 |
| P3 BC/Native replay | ✅ basic gate | 4950 samples (4650 BC + 300 DAgger); low-army run chose DEFEND=300/300, higher-army run chose ATTACK=100/100 with INFANTRY group; 0 rejects |
| P4 DAgger | ⚠️ two rounds | `dagger_commander.py`; first low-army 300 corrections, second high-army 200 corrections; merged candidate 5150 samples |
| P5 residual PPO | ⏸ blocked | Do not start a long PPO run until the 10k/DAgger gate is complete |
| Fixed skill harness | ✅ basic | AI0 200-step run reached `opening_done=True` at ≈step 150 and captured 8/8 modes (11 each); group coverage still comes from separate army scenarios |

The first DAgger round fixed the immediate mode collapse: mode/group now
change with the deployment state (DEFEND for low army, ATTACK/INFANTRY for
higher army).  The remaining gap is the route's **10k formal dataset** gate
and multi-round DAgger across maps/difficulties.  The current policy is
still effectively a two-mode policy and has not demonstrated PRODUCE/BUILD/
HARVEST/RETURN/SCOUT; that is a mode-coverage failure, not a PPO
hyperparameter problem.  Do not hide it with a longer PPO run.

The new harness shard now demonstrates all eight modes in collection, but
it is not yet a good BC promotion set: mixing 88 coverage samples into the
4,950 combat corpus produced a checkpoint that chose ATTACK for the low-army
test.  Keep `commander_bc_f0_dagger1_v2.pt` as the stable P3 checkpoint and
build a balanced, scenario-separated coverage set before retraining.

The second DAgger round also changed the policy (low-army replay became
BUILD=100), proving that the correction loop is active but not yet proving
that the new mode choice is strategically correct.  Keep the stable
checkpoint and require a held-out multi-scenario evaluation before promotion.

`commander_teacher.Scenario` now supplies state-conditioned labels for the
seven scenario families.  The next data pass must use those labels and v2
actions; do not mix clock-cycled coverage into BC again.

## Implementation status — 2026-10-22

The 10-19 table above stays as history.  These are the rows that carry weight
now, and they are stated in the units the rev-5 evidence standard requires
(`DAGGER_*` log fields, `md5`-pinned Native build `406943897aba300b8f0ad354eca653e3`).

| Stage | Status | Evidence / what it does **not** prove |
|---|---|---|
| P0 adapter/mask | ✅ | command ladder measurable (`ok`/`commands`/bank/limbo), miner slots excluded from every group mode, aircraft and dog caps enforced; hygiene in target23-25: `illegal_max=0`, `bans=[]`, `harvest=0`, `dog_press_max=2` |
| P1 fair view | ✅ | enemy buildings kept out of the policy tensor; `FairObservationView` |
| P2 teacher | ✅ built, ⚠️ strength unproven | rules now include `build-tech` (GAAIRC→GATECH→Prism), static defence, pocket/value/trade attack gates; **0 wins vs `AIDifficulty=0` in every long batch so far** |
| P2 recorder | ✅ | `dagger_commander.py --exec teacher`, incremental 200-decision flushes, `episode_outcome` recorded |
| P3 BC prior | ⚠️ corpus is stale | `commander_bc2.npz` 5792 samples (ATTACK 52.8% / PRODUCE 35.8% / DEFEND 445 / BUILD 2.7% / DEPLOY 52 / HARVEST 4) collected before the tech chain and the attack gates; `commander_bc2.pt` trained 3 epochs on it |
| P4 DAgger | ✅ loop, ⚠️ gate | rounds produce labels that change behaviour; never yet promoted on outcome |
| P5 residual PPO | ⏸ blocked | rev-5 gates (evidence standard, rules-in-observation, clean corpus) are open |
| Long-match outcome measurement | ✅ | `runs/_target13_judge.py` reads `DAGGER_DEF`/`DAGGER_PRESS`/`DAGGER_REASONS`; horizons, `bld_drop`, `hp_drop`, trades |

The binding constraint today is not the action surface and not target choice —
it is economy plus an army that idles between the rings (env5 at decision 1500:
31 units standing, `army_near=0`, `atk_ok=0`, base and army both at zero 550
decisions later).  Ordered next steps, exactly one gate per step:

1. Put rule knowledge into the observation (cost/range/damage/armour from
   `tensor_rules.full.json`) and retrain — the learner currently cannot express
   the range asymmetry (Comet 10 vs tower 5.5) that the siege line depends on.
2. Re-collect a clean corpus (`runs/_collect_bc3.sh` is ready: 4 arms
   env1/2/3/5 × 4 episodes × 6000 decisions, verdicts #90-95) with
   `HARVEST`/`RETURN` excluded and outcome labels present.  This is data
   hygiene, not a strength claim.
3. Only then re-open P5 residual PPO / P6 curriculum-and-league, using
   `AIDifficulty` as the curriculum ladder and outcome filtering on self-play.

Zero wins is not the ceiling of imitation; the attribution chain simply has not
finished — the prior was once trained on a teacher that produced no units at
all.  Acceptance is unchanged: stable wins over `AIDifficulty=0` in 6000+
decision games, at least one win over `AIDifficulty=2`, and one continuous
~3-hour match without a restart.

## Implementation status — 2026-10-23（录制器标签 / 多样性归因 / P5 先验）

One batch, four conditions, 8 episodes (`runs/abl/ablation_20261023.log`), plus three
offline Phase-C re-runs (`phasec_rerun.log`, `phasec_equal206.log`, `phasec_equal204.log`).
One row per pre-registered criterion; `accepted/rejected/commands` are in-corpus mechanical
checks and are quoted only as such (rev-5: they are not generalisation evidence).

| Gate | Measured | Verdict |
| --- | --- | --- |
| #217 outcome column | every episode reaching a terminal edge wrote its verdict (c2/c3/c4 100% `loss`); c1's 500 `unknown` rows are the 4000-decision cap, named | Clean corpus = **部分完成**: the column is real, filtering stays off until wins exist |
| #218 cell labels | `label_target_cell` coverage = 0.87–0.97 of `label_target_slot` on all four conditions (ratio gate 0.85) | **PASS** on the label-repair claim. The plan's absolute `coarse_distinct ≥ 50` was mis-calibrated by me — bc3c's 58 blocks came from 16 episodes, a 2-episode condition cannot reach it — rebased to `distinct_per_1k ≥ 20` against the bc3c reference 28.6 |
| #219 number⟨–⟩coverage | `phase=A eval_lines=5 cov_lines=5`, `phase=C eval_lines=15 cov_lines=15` | **PASS** — only after fixing the gate itself, which had printed PASS over zero measurement lines |
| #220 diversity | strictly equal 204-row arms: held-out `top1_mode` div1 0.331 → div3 0.663 (**+0.332**); in-corpus 0.792 → 0.588 (**−0.204**) | **INCONCLUSIVE per its own pre-registration** (in-corpus regression > 0.02 voids the comparison). Deeper: the arms collapse on *different* constant modes (div1 held-out pred BUILD 0.865, div3 pred ATTACK 0.601), so part of the "gain" is which constant 200 rows settled on |
| #220 reproducibility | the div3 pool is bit-identical across two runs (`POOLSIG 53faba7b7f69, 204`) yet retraining moved in-corpus 0.472 → 0.588 | Broken: `train_commander_bc_v2.py` has no `--seed` and sets no torch/DataLoader seed. Settling #220 needs a seed **and** ≥3 replicates (or ≥4 episodes per condition) |

P5 prior `runs/commander_p5.pt` (bc3c, all 4,090 usable rows, `--no-balance --epochs 20
--batch-size 8 --lr 3e-4`, 8 min): `ce_mode` passes `< 0.95` on every tier (in-corpus-seen
0.598 / near-map 0.524 / near-map2 0.948 / near-diff 0.431 / held-out 0.652) and held-out
`top1_mode` 0.713 is the best number this line has produced. It does **not** clear the other
two lines: collapse is 0.886 on near-map (>0.75), and the per-mode histogram gap stays
>0.10 everywhere (held-out pred ATTACK 0.674 vs label 0.494, PRODUCE 0.034 vs 0.287).
`target_cell` is still unsupervised in every sense that matters: `ce_target_cell` 3.59–4.86
against `ln(58)=4.06`, and in-corpus `top1_target_cell` 0.004 **on the rows it trained on**.

The blocker found while running the Step-3 replay is bigger than P5, and it turned out to be
**in the instrument, not the policy**. Under the fairness config (`--handicap 0 --scenario
none`, env1, md5 `406943897aba…` verified, no residue), P5 emits BUILD 1499/1500 with money
frozen at exactly 20000, `bld=0`, `placed=0`; the older `runs/abl/bc_vfull.pt` control fails
identically in the same harness. Two different checkpoints, same "nothing ever costs money" —
that is the signature of a broken press path, and #67 (rule teacher through the same script)
was set up as the discriminator. It says **YES**: the harness was the problem.

`eval_commander_v2.py` had two defects, both now fixed in
[ai/env/eval_commander_v2_harness.py](file:///C:/Projects/hsjj/ai/env/eval_commander_v2_harness.py)
and [ai/env/eval_commander_v2.py](file:///C:/Projects/hsjj/ai/env/eval_commander_v2.py):

1. **No scripted opening.** `Ra2Env._advance_opening` deploys the MCV and planner-builds
   Power Plant / Barracks / Ore Refinery / War Factory, so every corpus episode starts around
   `bld=5 army=16`. The bare eval started at `bld=0 mobile=6` with an undeployed ACV — a state
   the corpus never contains *and* the engine cannot spend from. The harness path
   (`eval_commander_v2_harness.py`) waits for `env.opening_done`; the bare path now fails fast
   with `EVAL_NO_BASE` instead of burning a 1500-step episode.
2. **No `prerequisite_map`.** `_prerequisites_met` only tests negative
   PrerequisiteGroups when the map is supplied; omitting it makes group-only-prerequisite
   items legal from an empty base, so the learner pressed buttons the engine silently refused
   (`accepted=1500 rejected=0 commands=72`, money frozen) and the run scored as a clean
   episode. Both eval paths now pass `sc.prerequisite_map` exactly as the collector does
   ([ai/env/dagger_commander.py:228-262](file:///C:/Projects/hsjj/ai/env/dagger_commander.py#L228-L262)).

Arm T (rule teacher, whole match, corrected harness, env127, `--units 8 --ai-players 1
--ai-difficulty 0 --handicap 0 --scenario none --seed 123`, `runs/p6_teacher.log`) spends and
reinvests: money 1798→1850→2452→3659→5728→5971→5157→4832→4148→2582→2681→3081 across steps
850–1400, miners 8→10, power 600/135→600/185, ATTACK orders issued, `reject=0`. Therefore the
2026-10-23 step-3 "P5 free-run FAIL" above is **void and must be read as unmeasured, not as a
policy verdict** — including the "P5 locks onto BUILD" reading. Arm P (P5 through the same
corrected protocol) is the first run of that checkpoint inside the state distribution the
corpus covers — and it gives a real verdict: `step=406 outcome=loss`, `my_hp=0`, `buildings=0`,
`units=0`, `money=7900`, `modes={'BUILD':177,'ATTACK':230}` against the teacher's
`step=1499 outcome=timeout`, `buildings=15`, `units=14`, `miners=9`.

| | teacher | P5 |
| --- | --- | --- |
| end | step 1499, timeout (alive) | step 406, loss |
| hp / buildings / units | 9558 / 15 / 14 | 0 / 0 / 0 |
| harvesters | 9 | 3, then 0 |
| unspent money | 3173 | 7900 |
| modes | BUILD 233, PRODUCE 46, ATTACK 326, NOOP 895 | BUILD 177, ATTACK 230, **PRODUCE 0**, NOOP 0 |
| explored | 4.1% | 2.4% |

So P5 is not BUILD-locked and does not have frozen money: it spends ~8.3k opening a base
(power 200→400, miners 1→3) and then **never presses PRODUCE** — it raises no army, so
`AIDifficulty=0` walks in and the base is gone by step 406 with 7900 still in the bank. The
second defect is that it never idles (NOOP 0 vs the teacher's 60% of steps), which is the same
collapse already visible offline (held-out predicted ATTACK 0.674 vs label 0.494, PRODUCE 0.034
vs 0.287). Before any recipe change, the next arm-P run must print per-step **mode-mask
legality**: if PRODUCE was legal on most steps and chosen zero times, the prior is collapsed;
if it was rarely legal, the diagnosis is the mask, and re-balancing labels would fix nothing.

Two follow-ups the audit produced. **(a) Fairness is correct but not verifiable from the
artifact**: `grid[1]` (known) is a nearest-neighbour 512→64 resample, so 90.8% of visible
enemy entity rows sit on coarse cells whose known-channel sample is 0. Per-object
`OBJECT_FLAGS["discovered"]` gating happens at fine resolution inside
`FairObservationView.filter` before encoding, so nothing hidden is consumed — but a reviewer
cannot prove that from the tensor. #98 stores the raw flags word and #27's fix is to build
`grid[1]` as a block-max over each 8×8 block; both ride the same `obs_version` bump as #88.
**(b) #88 needs no re-collection** — `entities[...,5]` dequantises to `item_id` losslessly,
18/18 recovered ids resolve in the rules table, and item ids are stable across instances;
current rule-feature coverage is 161807/463995 = 34.9% of visible entity rows, and the
remaining 38 entity-only ids need one ~2-minute catalog dump.

#88 (rules into the observation) still gates the promotion corpus; #60 PPO stays blocked.

## 2026-10-23 夜 — #99 判定：掩码无罪，PRODUCE 欠预测与 NOOP 缺失是两处结构性缺陷

P7 两臂各 1500 决策、`AIDifficulty=0`、`--handicap 0`、同图同种子，harness 现在逐步打印
mode 掩码合法率（`V2_HARNESS_LEGAL_ATTR`）：

| | arm P（P5 checkpoint） | arm T（规则教师） |
|---|---|---|
| 结局 | `loss` step 1432，`my_hp=0 units=0 buildings=0` 余额 19175 | `timeout` 活满 1500，`units=29 buildings=13` 余额 12697 |
| PRODUCE 合法步 | **1233 / 1433 = 86.0%** | 581 / 1500 = 38.7% |
| 合法时选择 | PRODUCE 20（1.6%）·ATTACK 937·BUILD 276 | PRODUCE 257（44.2%）·BUILD 168·NOOP 101·ATTACK 55 |
| 平均每步合法条目 | 25.18 | 7.54 |
| NOOP | **0** | 631（42%） |

也就是说学习者拿到的 PRODUCE 合法机会是教师的 **2.1 倍**、可选条目 3.3 倍，转化率 1.6% vs 44%。
掩码不是瓶颈（`runs/_p7_attr.sh` 里预注册的判据落在"掩码无罪"那一支）。p6 那次"BUILD 卡死、
钱冻在 7900、step 406 被推平"的读数作废——同一个种子在补齐计数后跑到 1432 步、余额 19175。

离线交叉核对（`runs/commander_bc3.npz`，4090 行，`obs_version 3`）：

- `label_mode` 里 **NOOP 0 行**，而 `mask_mode[NOOP]` 在 4090/4090 全部合法。根因在采集端：
  `env/dagger_commander.py:439-440` 把"引擎返回 0 条命令"的标签判为死标签丢弃，而 NOOP 按定义
  就是 0 条命令。实时日志 `runs/dagger_bc3_env1.out.log` 在 step=2450 处 `samples=174 / dead=252`
  ——扔掉的比留下的还多。教师 42~60% 的决策是等待，这部分语料**从未入库**，且无法离线补回（那些
  状态没被写出来）。因此 BC 只能学到"每一步都必须按一个按钮"。
- 即使教师强制，PRODUCE 也欠预测：in-corpus 预测边际 0.102 vs 标签 0.262，held-out 0.034 vs 0.287
  （`runs/p5_eval.log` 的 `ABL_MIX`）。整表 top-1 有 0.760（多数类只有 0.529），所以这不是"整头塌成
  多数类"，而是**单类塌**：`top1_mode` 高，PRODUCE 的召回几乎为零。
- 为什么偏偏是 PRODUCE：观测里没有造价、没有队列余量，模型无从判断"现在这 500 块够买什么"。
  这正是 #88（规则卡片进观测）要解决的第一个可测量症状。

结论：下一轮不再加"选目标"的门，而是把采集/观测侧的结构性缺口一次补完再重采（#66）：
NOOP 免于死标签过滤、类型规则卡片（#88）、原始 `flags` 列（#98）、`grid[1]` 改块内取最大（#27）、
`episode_outcome` 与地图尺度列。#60 PPO 仍封死在这些之前。

## 2026-10-23 深夜 — #88 第一次判负，以及"单次抽样的对照不可信"

观测/语料侧的四条结构性修复已离线落地（都在下一次重采 #66 之前，全部只读语料验证过）：

- **NOOP 标签**（`env/dagger_commander.py` 新增 `is_dead_label`，`env/test_dagger_labels.py` 8/8）：
  旧过滤把"引擎返回 0 条命令"当死标签扔，而 NOOP 的 0 条命令正是它的语义，所以 bc3 里
  NOOP 合法 4090/4090 行、标签 0 行。这条修法不需要重采也解释得通——扔掉的行本来就没写出来。
- **`grid[1]` 改块内取最大**（`_resize_map_max`，`env/test_obs_fairness.py`）：最近邻只取 8×8 块中心，
  所以 90.8% 可见敌方行落在 known=0 的粗格上。`grid[0]`/`grid[2]` 明确不动：前者是 MOVE 合法性来源
  （44/44 探针是按中心采样测的），后者块内取最大会把一整格矿当量。
- **原始 flags 入语料**（`entity_flags` int32，`OBS_VERSION=4` 单一归属在 `commander_observation.py`；
  `runs/_fair_check_corpus.py` 出 `FAIR_CHECK rows_enemy=… leaked=… flags_absent=…`）。
  活对象的 flags 一定带 bit0（那位就是 alive），所以 `flags==0` 只可能是老 shard 合并补的零，
  单独计数，不当泄漏——否则混语料会假报警拦下整批。
- 顺手把 `record_commander_harness.py` 从硬写 `obs_version=3` 改成引用同一个常量并写 `entity_flags`：
  审阅发现这条记录路径若哪天开批，会把 v4 语义的张量标成 v3。

规则卡片（#88）第一次上真判据就**判负**，且负得有价值：

| 20 epoch（bc3c，--no-balance） | 无卡片对照 | 卡片 |
|---|---|---|
| in-corpus `pred PRODUCE` | 0.129 | 0.122 |
| in-corpus item top-1 | 0.496 | 0.435 |
| held-out item top-1 | 0.311 | 0.322 |

过程中还纠了两处我自己的设计错：卡片列原本是**裸值**拼进一个每列都 `min(x/scale,1)` 的实体向量里
（damage 到 41.7、power −1..10，比旁边 10 列大 40 倍），现在 builder 按列 `clip(offset+raw/scale,0,1)`
并把参考常量写进 npz；item 头原本被我写成"分解式替换记忆式"，等于删掉 1024 列的记忆容量
（in-corpus item 0.623→0.442 就是这么来的），现在改成加性、`item_ctx` 零初始化，
使"带卡片模型在初始化时与不带卡片完全相同"，热启动不受扰。

真正卡住判定的是**方差**：同一份配方今天重训的无卡片对照 item top-1 只有 0.496，而线上 P5 在
同一档上是 0.623。也就是说单次训练抽样的抖动比要判的 ±0.06 效应还大。所以 #97 从"可复现性加分项"
升级成判据成立的前提：训练器已加 `--seed`（`random`/`np`/`torch`/`cuda` + DataLoader 与
WeightedRandomSampler 的 `generator`，只设全局 seed 是常见假复现），种子写进 checkpoint 与日志。
`env/test_bc_seed.py` 双设备绿：CPU 逐位复现；CUDA 同种子仍有 1.47e-4 差（cuDNN conv-backward 归约），
比种子间 1.23e-1 小三个数量级，故 GPU 上断言的是"比值"而不是"逐位"。
判负结论目前是**临时**的：`runs/_card_repeat_ab.sh` 正在按 P5 配方跑 2 臂 × 3 种子，
读数只看均值±散布。往后任何 A/B 不到这个规格就不许下结论——这条同样适用于今晚之前那些
单抽样结论（#220 多样性判定、三轴消融都测在同一个噪声地板上）。

## #66 的门禁先于数据写好（06:50，等 CARD_REPEAT 期间）

重采批不再"跑完再看数据合不合用"，而是**必须先过一个阈值在落盘前就写死的体检**：
`runs/_collect_bc4.sh` + `runs/_check_corpus_gates.py`。门禁 FAIL 就不打印训练命令、
脚本直接 `exit 1`。理由很直白：今晚之前所有"某个头学不出来"的结论，事后都发现是
记录器没写这一列——如果验收只看结局，这类缺陷会第四次被算成模仿上限。

体检在两份旧语料上先跑过（这就是它对错的证明）：

| 门禁 | bc3 | bc3c（离线补 cell） | 判据 |
|---|---|---|---|
| `rows` | 4090 FAIL | 4090 FAIL | ≥6000 |
| `obs_version` | 3 FAIL | 3 FAIL | 全库 =4 |
| `noop_labels`（监督行） | **0** FAIL | **0** FAIL | >0 |
| `episode_outcome` | 列不存在 FAIL | 列不存在 FAIL | unknown=0 |
| `fairness` | 无 flags 列 FAIL | 无 flags 列 FAIL | leaked=0 |
| `target_cell`（监督行/去重值，装载后口径） | 145 / **1** FAIL | **2031 / 58** PASS | ≥500 且 distinct>1 |
| BUILD / PRODUCE / HARVEST | 17.3% / 26.2% / 0 PASS | 同 | >5% / ≥5% / ≤8 |

`target_cell` 那一行同时结掉两件事：一是 #96 的回填**实测**兑现了"2164 条 ATTACK 里约
1886 条能拿到可用定位标签"的预测（1874，差 0.6%）；二是它暴露了口径陷阱——按"掩码非空"
数会把 bc3 的 cell 数成 4090 行 / 2 个值，"全库只有一个值"这个致命缺陷就被统计口径盖掉了。
`masked_ce` 的 `valid &= masks.gather(label)` 决定只有**标签落在自己掩码里**的行才有梯度，
所以覆盖率与 distinct 都只能在监督行上算，这条已写进脚本抬头。

还有第二种口径陷阱，比"掩码非空"更隐蔽：**同一份 mask 要用装载后（粗化）的那份算**。
语料存 FINE `[N,512*512]`，loader 先 `coarse_cell`/`coarse_mask` 再 gather
（`train_commander_bc_v2.py:104-117`），所以目标站在不可通行的细像素上、只要它 8×8 块合法
就仍有梯度 —— 按 fine 算会**低估**监督。实测 bc3c：fine-exact 1874/571 → 装载后 **2031/58**，
平均合法列 1338.6 → **37.4**。门禁按装载后那套（判的就是模型真正被训练的那个集合），
两个口径都打印。推论要记住：cell 头的实际任务是"64×64 粗网、每行 37 选 1、全库只有 58 个
不同目标"，以后再说"定位头学不会"必须先说清是 coarse 还是 fine。

其余五条 FAIL 全是旧语料的形状，不是能在离线脚本里修的：NOOP 那 0 行是**没写出来**的状态，
补不回来。所以 #66 是唯一的出路，臂用 env1/2/3/5（env4 有开局 limbo 自锁记录），配方与 bc3
逐字一致，只多一层 `runs/_bc4_armed` 武装标记与每臂 `_instance_guard` 预检。
另外加了一条防回归：合并行数 >40000 就停下——那是"把 cell 写进采样 tuple"这个已知陷阱
会让每条决策都变成标签的第一个信号。

### `unit_slot` 只有 3.6% 有监督，但这是对的——顺带量出一条条令事实

bc3c 的 `unit_slot` 监督行只有 **146/4090**（掩码里平均 28.1 个合法列），第一眼看和前两个
"没监督的头"一模一样。交叉表把它否掉了：

```
supervised(unit_slot) == (group == SLOT)   146 == 146，两个方向零差
按模式看 group 标签：ATTACK 2164 全 ALL / PRODUCE 1072 全 ALL / BUILD 708 全 ALL
                      SCOUT 145 全 SLOT / DEPLOY 1 全 SLOT
```

按契约，只有"单选一个单位"的按压才需要单元槽位，组命令的选择由 `group` 头承担——所以
3.6% 是**语义正确**，不是记录缺口，补它反而会教出错误语义。这条不变式已升成门禁
`slot_matches_group`（一旦哪天真出现漂移，那是语义变了，不能用"某个头 top1 低"解释）。

顺带被这条交叉表说清的是另一件事：**教师的 2164 条 ATTACK 全部是 group=ALL，从来不分兵**
（VEHICLES / INFANTRY 两个子组在语料里一次都没出现过）。所以学习器无论如何学不出
"装甲先行、步兵留守"这类分工——这不是模仿上限，是条令没这个动作。按"收住教师"的决定，
本轮不加规则，只把事实写在这里，免得日后"军队不会分兵"再被算成模型的问题。

`runs/_gates_selftest.py` 是"体检工具的体检"，四条断言全绿：pass A 真阈值下只许
`rows`/`target_cell` 两条 FAIL；pass B 把行数阈值降到 1 后必须 fail=0（证明绿色可达，
70 分钟的批不会被脚本自己的形状误读拦死）；pass C 真泄漏必须报 `leaked=5` 而不是被
`flags_absent` 吸收；pass D 故意造一条"声称单点却不给 unit_slot"的漂移必须被抓住。
它第一次运行就抓到我自己的 bug（`None in (ndarray, ...)` 触发行级比较直接抛 ValueError），
这正是它存在的理由。

## #88 规则卡片 A/B 终判：判负（2026-10-23 23:45）

3 种子 × 2 臂（bc3c、`--no-balance`、20 epoch、P5 原配方 lr3e-4/批 8），
`runs/_card_repeat.out.log` 末行 `failures=0 sum_rc=0`，判据文字在数据落盘前就注册：
**过 = B 臂 in-corpus `pred PRODUCE` ≥ A + 0.05 且 B 臂 `top1_item_id` ≥ A − 0.02**。

| 指标（3 种子均值 ± 散布） | A 无卡 | B 有卡 | Δ | 门禁 |
| --- | --- | --- | --- | --- |
| `pred PRODUCE`(in) | 0.163 ±0.050 (0.138–0.188) | 0.169 ±0.020 (0.161–0.181) | **+0.006** | ≥+0.05 → **FAIL** |
| `top1_item_id`(in) | 0.556 ±0.077 (0.512–0.589) | 0.602 ±0.084 (0.565–0.649) | +0.046 | ≥−0.02 → PASS |
| `top1_item_id`(held) | 0.274 ±0.067 | 0.337 ±0.133 | +0.063 | 不是判据列 |
| `top1_mode`(in) | 0.766 ±0.031 | 0.759 ±0.020 | −0.007 | 不是判据列 |
| P5 参照 | produce 0.102 / item 0.623 / held 0.244 | | | |

结论按预注册文字执行：**门禁是合取式，所以这就是判负，卡片不作为修复采纳**。
不降阈值；不拿 held-out 那列的 +0.063 翻案（它不是注册的那一列）；`+0.006` 也不许写成
"有微弱收益"——A 臂上界 0.188 高于 B 臂下界 0.161，两臂区间重叠，方向都不成立。
负结论自身也带两条警告：I-3 已确认两臂初始权重不共享（只能读均值±散布，不能逐种子配对）；
bc3c 的 mode 列 NOOP=0 行，所以本轮测的是"无等待标签的数据上卡片能否推动 PRODUCE"。
重采（bc4）之后按同一门禁重跑一次，阈值一个字节都不改。

值得记一笔的副产品：两臂 `pred PRODUCE`（0.163/0.169）都明显高于 P5 参照（0.102），
说明这一档 PRODUCE 的回升来自**数据与配方**（bc3c 回填 + `--no-balance`），不是卡片；
卡片代码留在主干（init 全零、对 mode/group/queue 无伤害），但路线上任何一步都不许再把它
当成"规则知识进观测已见效"。

同一份 eval 顺手量到、尚未解释的新事实：cell 头在**有监督**（2031 行 / 58 个粗目标 /
每行 37.4 个合法列）的条件下，in-corpus `top1_target_cell` 仍只有 **0.006**（P5 参照 0.004）。
"这个头没标签"从今晚起不再是可用解释；但 0.006 是按全部 4090 行除的，监督子集上约 1.2%，
在没单独测之前也不许反过来宣称"定位学不会"。

## 2026-10-24 早 — 复盘：六次归因改写都不是模型能力问题；以及教师条令的标签支撑只有 5 个模式

复盘的范围是 10-20 以来的六次"0 胜归因"（配方 → 标签覆盖 → 多样性 → 对照臂 → 种子抖动 →
协议对等），加上今天这一整天的测量。结论先写：**每一次改写都把原因从模型挪到了上游，没有一次
最后停在"网络不够大 / 优化不够好"上。**今天的账目：

| 症状 | 实测 | 落点 |
|---|---|---|
| P5 全程不按 PRODUCE | produce-legal 86.0%、每步 25.2 个合法条目，仍只按 1.6% | 掩码无罪（#99），先验塌陷 |
| 先验塌陷为什么 | `label_mode` NOOP=0 行，`mask_mode[NOOP]` 4090/4090 合法 | 记录器死按钮过滤（#100） |
| cell 头没有监督 | 145 行 / 1 个值；coarse 口径 2031 / 58 | 标签渠道（#91/#96）+ 口径陷阱 |
| 结局不可用 | 列不存在 | 记录器（#90） |
| 公平性不可复验 | flags 未入库；grid[1] 最近邻漏 90.8% 敌方行 | #98 / #101 |
| 均衡训练 TOP1 0.002 | `--no-balance` 后 0.550 | 配方（#BC 均衡塌陷） |
| 卡片没用 | Δ+0.006，小于种子散布 0.05–0.08 | 输入/架构不是瓶颈（#88 判负） |

所以 BC 从未拿到过一份"完整、可复验、支撑覆盖正常"的标签集。P8（先验回放）与 P9（胜局）
是第一次对**学习者本身**的测量，此前所有"模仿上限"的读数都应视为未测。

### 新模式支撑表（bc3 与 bc3c 相同，4090 行）

| 模式 | 合法率 | 标签 | | 模式 | 合法率 | 标签 |
|---|---|---|---|---|---|---|
| NOOP | 100.0% | **0** | | PRODUCE | 78.6% | 1072 |
| MOVE | 100.0% | **0** | | BUILD | 78.6% | 708 |
| ATTACK | 100.0% | 2164 | | SCOUT | 100.0% | 145 |
| DEFEND | 100.0% | **0** | | RETREAT | 100.0% | **0** |
| HARVEST | 100.0% | **0** | | DEPLOY | 95.1% | 1 |
| RETURN | 97.0% | **0** | | | | |

有效标签支撑 = {ATTACK, PRODUCE, BUILD, SCOUT} 共 4089/4090 行；bc4 补上 NOOP 之后是 5 个模式。
两条推论写死在这里：

1. **学习者不可能学出 MOVE / DEFEND / RETREAT / HARVEST / DEPLOY。** 这是教师条令的缺口，
   不是模型上限——教师 2164 条 ATTACK 全是 group=ALL、从不分兵（另见上文交叉表）。要这些行为
   只能改教师（#48 等）然后重采，不能靠换损失、加头、加数据解决。HARVEST 除外（矿车零命令自循环，
   不该学）。
2. **不要为这条缺陷加"合法多但没标签就拦"的门。** 实测会误杀 5 个条令缺席模式（MOVE/DEFEND/
   HARVEST/RETURN/RETREAT 合法率 95–100%、标签 0）。NOOP 之所以是 bug，因为它是唯一的
   "零命令"动作，死按钮过滤器只可能吃它——所以现有的 `noop_labels` 门就是这类缺陷的通式，
   不再另加门（会挡住合法语料的门，比漏一条更糟）。

### 论文锚点 v2（id 与标题逐字来自 arXiv API，2026-10-24 核）

| 锚点 | 对应的本地数字 | 采纳与否 |
|---|---|---|
| [2111.10919](https://arxiv.org/abs/2111.10919) *Offline Reinforcement Learning: Fundamental Barriers for Value Function Approximation* | 教师条令 = 数据支撑上限（上表：5/11 个模式有标签） | 采纳为**解释**：支撑不足时任何算法都无法保证好策略，"0 胜"不能先算给网络。不因此改算法。 |
| [1812.02900](https://arxiv.org/abs/1812.02900) *Off-Policy Deep Reinforcement Learning without Exploration*；[2006.04779](https://arxiv.org/abs/2006.04779) *Conservative Q-Learning for Offline Reinforcement Learning* | NOOP 0 行 → P5 NOOP 0/1433；PRODUCE held-out pred 0.034 vs label 0.287 | **不采纳**离线 RL。我们的缺陷是数据/支撑，不是价值估计；PPO（#60）仍封在 P5 胜利之后。 |
| [2006.14171](https://arxiv.org/abs/2006.14171) *A Closer Look at Invalid Action Masking in Policy Gradient Algorithms* | P5 produce-legal 86.0%、25.2 条目/步，仍只按 1.6% | 采纳：掩码改的是梯度不是行为；#99"掩码无罪"有理论对照。 |
| [2108.03298](https://arxiv.org/abs/2108.03298) *What Matters in Learning from Offline Human Demonstrations for Robot Manipulation* | 卡片 +0.006 vs 数据+配方把 pred PRODUCE 从 0.102 抬到 0.163/0.169 | 采纳：数据质量/数量压过架构，所以 #88 判负后不加头。 |
| [2108.13264](https://arxiv.org/abs/2108.13264) *Deep Reinforcement Learning at the Edge of the Statistical Precipice* | #88 的种子散布 ±0.05–0.08 > 效应 0.006；n=3 | 部分采纳：n=3 低于其推荐，不引入 IQM/分层 bootstrap；把"Δ 必须大于种子散布"写死为 A/B 判据。 |
| [2007.07314](https://arxiv.org/abs/2007.07314) *Long-tail learning via logit adjustment* | 逆频率均衡 TOP1 0.002；`--no-balance` 0.550 | 采纳前半：不均衡训练；若日后需要恢复真实先验，在**推断期**做先验校正，而不是训练期重加权。 |
| [2407.15007](https://arxiv.org/abs/2407.15007) / [2410.18647](https://arxiv.org/abs/2410.18647) / [2112.00950](https://arxiv.org/abs/2112.00950) | 见上文 145 行表 | 不变。 |

项目锚点：[yxc20089/OpenRA-RL](https://github.com/yxc20089/OpenRA-RL)（MIT，README 自述
"Play Red Alert with AI agents. LLMs, scripted bots, or RL…through a Python API"）是 **OpenRA
引擎**上的 agent 框架（MCP 工具 + 并发），不能替代原生引擎验收，不采纳；它的价值只是"另一台
引擎上同类问题的公开对照"。二手报道称 Qwen3-32B 5 局全平、经济好战斗零分，**未核原始评测，
不写进判据**。[google-research/rliable](https://github.com/google-research/rliable)
（Apache-2.0）工具可用但 n=3 不适用，同上。

### 下一步（门已固定，不随结果改）

`bc5 落盘 → _check_corpus_gates.py（fail>0 停）→ _train_bc5_prior.sh（O1–O4）→
_p8_replay_bc5.sh（N1–N4）→ P9（6000 决策 vs AIDifficulty=0，胜负判据在这里）`。
（bc4 已按上节作废；下游脚本已复制为 bc5 版，判据不动。）
P8 的判据解析器已在两组合成日志上验过：全过组合 `exit 0`，N2 失败组合 `exit 1` 且
`P8_FAILED N2_produce_spent`；N1 的 0.10 边界按 `>=` 判，边界值算过。




## 2026-10-23 凌晨 — bc4 作废：v2 掩码把教师每一条 SCOUT 判成非法（改写 #100 的归因）

bc4 采到第 9 局时停下（`runs/_bc4_armed` 撤除、驱动与引擎杀掉、11 个 npz 隔离，未合并未训练）。
停批依据是预注册规则：部分批已经证明机械性缺陷 → 停掉其余，修完再用新判据重验。

### 证据

| 读数 | 数值 | 来源 |
|---|---|---|
| bc4 日志中 `teacher=NOOP` | **0 / 567** 行 | `runs/dagger_bc4_env*.out.log` |
| bc4 日志中 `exec=NOOP` | 316，且 316/316 对应 `teacher=SCOUT` | 同上 |
| bc4 教师的 SCOUT 合法率 | **0 / 316** | 同上 |
| P7 教师臂 `teacher_invalid` | **631**，与 `modes NOOP=631` 一比一 | `runs/p7_teacher.log` |

教师空闲时的动作是 SCOUT（`_first_passable_target`：选**最远的**可通行格），那个格子按定义
几乎总是未探索；v2 的 `target_cell` 掩码却是 `passable ∩ known`，于是每一条 SCOUT 都越界。
采集器与评测 harness 对非法教师动作的处理都是"静默换成默认 NOOP 且不计样本"
（`dagger_commander.py:441-442`、`eval_commander_v2_harness.py:231-235`），所以：
bc4 里既没有 SCOUT 标签，也没有 NOOP 标签；P7 那个"教师 NOOP 42%"不是教师在等，是 631 条
被吞掉的 SCOUT。**它也不是"教师 42~60% 决策在等待"的证据——教师从未发出过 NOOP。**

这条同时改写 06:50 那段自己写下的归因："NOOP 是唯一的零命令动作，死按钮过滤器只可能吃它"。
过滤器只能吃掉**已发出**的标签；真实链路是 SCOUT 先被掩码判非法、被替换成执行器 NOOP，
标签从未生成。#100 的 NOOP 豁免仍然是必要的（它保证教师真发出 NOOP 时不被丢），但**不是充分条件**——
还必须有教师真的发出 NOOP，这就是下面的冷却。

### 修法（公平性论证）

- `native_commander_adapter.v2_cell_valid`：已知格按真实通行性，未知格一律可点。
  点进迷雾是人类玩家本来就有的操作（引擎自己寻路），既不该禁止侦察，也不该用隐藏地形去判合法性。
- `_order_cell_ok`：执行器接受迷雾格命令；**规则侧选目标仍用 `_cell_valid`（真实通行性）**，
  所以教师不会瞄准山体，执行侧也不读隐藏地图。已知阻挡格仍然禁。
- `commander_teacher`：空闲时 SCOUT 每 40 帧（窗口 10）重发一次，其余空闲决策返回
  `hold-no-target` → 真正的 NOOP 标签。移动命令发出后会持续执行，所以一次按键仍能侦察到位。

离线：`env/test_fog_target_cell.py` 17 项全绿；教师套件加入"窗口内 SCOUT / 窗口外 NOOP"两条断言。
单局 300 决策探针（env1/arctic_circle）实测：

```
rows=98  label_mode: BUILD 38 / NOOP 31 / SCOUT 23 / PRODUCE 6
supervised 98/98   exec==teacher 98/98
```

### bc5

`runs/_collect_bc5.sh` 已起：4 臂 × 4 局 × 6000 决策，臂 env1/2/3/5，配方与 bc3/bc4 逐字一致；
教师/适配器/采集器/观测/合并器 md5 硬钉（`7a5724f3…` / `ca2da441…` / `d9f90e93…` / `f3c3aba0…` / `5e3f2dbe…`），
`env/test_fog_target_cell.py` 进 preflight。落盘判据（写在数据之前，不回改）：
`_check_corpus_gates.py` fail=0，且合并后 **SCOUT 监督行 > 0**、NOOP 监督行 > 0。

### bc5 落盘（16/16 局，门禁 fail=0）

| 项 | 数值 |
|---|---|
| 行数 | 15009（门禁 ≥6000） |
| mode 监督 | NOOP 5694（37.9%）· SCOUT 5053（33.7%）· ATTACK 1949 · BUILD 1272 · PRODUCE 1038 · DEPLOY 3 |
| target_cell | 监督 7002 行 / 57 个粗目标（bc3 是 145 / 1） |
| unit_slot ↔ group=SLOT | 5056 == 5056，零分歧 |
| 公平性 | `FAIR_CHECK rows_enemy=997313 leaked=0 flags_absent=0` |
| 结局 | 16/16 terminal，**全是 loss**（基地被摧毁） |

SCOUT 5053 与 NOOP 5694 是这轮修复的直接兑现：bc4 里两者都是 0。语料形状已干净，
但**教师仍然 0 胜**——本批不改变胜负，先验只是模仿一个会输的教师。胜负判据仍在 P9。

下一步：`_train_bc5_prior.sh`（3 种子 × 8 epoch，O1–O4 预注册判据，任一 FAIL 不授权 P8）。

### bc5 先验门禁：O1/O4 FAIL（09:57，判据未改）

| 判据 | 结果 | 数字（3 种子均值 ± 散布） |
|---|---|---|
| O1 无单类塌陷 | **FAIL** | max\|pred−label\| = 0.368 ± 0.078（阀值 0.15） |
| O2 NOOP pred/label | PASS | 1.443（但散布 1.799：seed1 塌到 SCOUT 0.657/SCOUT 0.771） |
| O3 held-out − in-corpus | PASS | −0.019 |
| O4 PRODUCE pred/label | **FAIL** | **0.000** —— 三个种子、两个 tier 的掩码内 argmax 从未选过 PRODUCE |

两个 FAIL 各有独立根因，都不是“阈值太严”：

1. **O1 = 教师 SCOUT 冷却是一个观测学不到的隐相位。** 教师按 `frame % 40 < 10`
   发 SCOUT（`commander_teacher.py:1766`），frame 在观测里只以 `frame/100000`
   混在 16 维 global 中（`commander_observation.py:151`）。同一条状态因此一半标
   SCOUT、一半标 NOOP；8 个 epoch 的 MLP 学不出 40 帧周期，masked argmax 只能在
   两个大类里挑一个——seed0/2 挑 NOOP（0.78/0.76），seed1 挑 SCOUT（0.66）。
   bc5 的 NOOP 5694 + SCOUT 5053 正是这个周期的两半。
2. **O4 = 语料里没有“持续生产”的行为可学。** PRODUCE 只占 6.8%，且教师本人
   在 1450 决策后基本不再买兵（11k 现金不动）；模型学到的就是“不按生产”。
   这不是模式头 bug：`_abl_eval` 只在有标签且合法的行上统计，PRODUCE 在这些行上
   是合法且被监督的，argmax 仍然 0 次选中。

按预注册规则，先验未过 → **不授权 P8**，`_p8_armed` 未创建。BC 的 0/0 不是
“BC 不能赢”的证据，因为教师控制组本身 16/16 输。

### 教师 0 胜的机制（bc5 的 16 局复盘）

不是经济崩，也不是建造卡死。env1 两局可复现的链条：

- 基地其实建满：2 精炼厂、2 车厂、2 战斗实验室、空军指挥部、维修厂、4 个机枪堡，
  `bld=16` 从 step 1150 站到 2150；军队从 21 长到 **44（step 2150）/ 57（另一局）**。
- 但 `enemy_bld_hp` 从 8000 一路只涨：950=13700 → 1300=19803 → 2150=27350。
  **我方的进攻没有拆掉任何建筑**。原因写在 `_attack_target` 的 docstring 里：
  口袋测试要求 `army_value ≥ 1.5 ×` 目标周围所有建筑+守军价值，敌方 39 栋的
  核心永远过不了，军队只打边缘矿车/小口袋。
- 等到 2150 口袋终于放行（atk_val 33700/def 22200，57 人出击），对方的
  `soviet_nuclear_missile_silo` 已经在场（`tgt=soviet_nuclear_missile_silo:5000:8500`）；
  2150→2250 军队 44→0、基地 16→0，一局在 2394 决策结束。
- 同期 `fac=1 busy=1 queued=1` 而基地有 2 座车厂：第二个车厂的队列从未出现，
  11–17k 现金只能靠单队列转化。

所以“军团化/撤退/升级”不是本轮的主要缺口；缺口是**没有拆基地的手段**：
口袋门把攻城推迟到对方超级武器就位，而军队组成（`atk_val 15900 / 44 ≈ 361`）
以步兵为主，打不动重甲。

### 攻城探针（2026-10-23 10:02 起，判据写在数据前）

`HSJJ_SIEGE=1`（临时开关，验证后要么固化要么删除）加在攻击块最前面：敌方
Construction Yard 可见且 `army ≥ 24` 时，全组直接 ATTACK 那个 yard，
不经过口袋/战利品门。4 实例 × 1 局 × 6000 决策，配方同 bc5。

判据：
- **S1** 至少 1/4 局 `enemy_bld_hp` 出现 ≥3000 的净下降（证明这条路能拆建筑）；
- **S2** 至少 1/4 局 `outcome=win`（6000 决策内）；
- 若 S1 不过：ATTACK 对建筑无效或军队在抵达前被消耗，攻城路线作废，转向
  “打经济/打矿车”或 PPO；若 S1 过而 S2 不过：按剩余血量/时间调整阈值再跑一批。

### 攻城首批结果（2026-10-23 10:02–10:12，4 局）

**S1 FAIL、S2 FAIL（0/4）。** 四臂全部在 2017/2597/2954/2954 决策判负，
`enemy_bld_hp` 净下降 **0**（env1 4250→31100 单调上升，末值=峰值）。

但“攻城分支没开火”是错的：`DAGGER_REASONS` 里 `siege-yard` 在四局分别出现
202/97/167/139 次，目标 yard 确实进了 `_enemy_targets`（`enemy_yard=1`），
之前“Construction Yard 无前置所以被过滤”的推断是错的，应作废。

真正的现象：**命令 `ok=True`，军队却不动**。env1 全程
`d_army_med` 3.0–10.0 格（bc5 同图曾到 33.6），`army_near` 44/53，
即部队一直待在基地 12 格内；同期 `enemy_bld_hp` 一次下降都没有。
对照 `_attack_probe2_env5.log`（2026-10-22）：ATTACK_MOVE 打最近的敌方建筑，
`d_min` 44→1.0、目标 hp 400→107，证明“建筑能打、部队会走”。

所以差异不在命令通道，而在**这条围城决策本身**（目标格/重发频率/组装）。
单实例 1200 决策探针已加 `DAGGER_ATK`（目标格、目标血量、ok/原因）在跑，
判定标准：目标格若为异常值（如 0,0）或单元数异常 → 路径取错；
若格与血量正常而部队仍不动 → 每决策重发 ATTACK 复位了寻路/任务，
下一版把攻城改为**低频重发**（repeat 保持 8/16 决策）再验。

### 运动学定位（2026-10-23 10:33–10:41，`_move_diag_probe.py`，env5）

判定探针在同一局里依次发三条命令，结果把上面两个分支都排除了：

| 阶段 | 命令 | 目标 | 结果 |
|---|---|---|---|
| A | 全组 14 单位 ATTACK_MOVE | 距集结点 3 格的通行格 (49,85) | **14/14 移动**，`d_min=0.0`，mission 5→2 维持 15+ 决策 |
| B | 单兵 MOVE | 同格 | 已在格上，无位移（无信息量） |
| C | 同一组 14 单位 ATTACK_MOVE | 敌兵营格 (44,43) | 命令被接受（seq=16、state 2/code 0），**5 决策内全部回 Guard，`d_min` 恒定 41.1，hp=1000 不动** |

所以：
- 命令通道、组选、单位资格都正常（A 证明）；
- **重发频率也不是原因**——C 的第一条命令就没生效，与之后每 10 决策重发无关；
- 目标格不是异常值：(44,43) 在界内、`order_cell_ok=True`、`passable=True`；
- 引擎对“到兵营格”的攻击移动**立即放弃**（mission 数帧内回 Guard = 寻路失败/目标格不可达的典型形状）。

结论：4 臂 0 伤害的直接原因不是“部队不会走”，而是**攻城分支把全军指向了一个引擎到不了的格子**。
在确认是地形隔断还是自家建筑围死之前，不改阈值、不改重发频率。
连通性探针 `_reach_probe.py`（地形 BFS × 自身建筑遮挡 BFS × 两端 ASCII 图）正在跑，
它决定下一步是“换可达目标”还是“别把自家门堵死”。



### 瞄准规则定位与修法（2026-10-23 10:49–10:57，`_reach_probe.py` / `_aim_probe.py`，env5）

连通性（修正 bool 掩码误读后）：图 122×122、可走 5294 格，基地→兵营**全部可达**；
自身 5 栋建筑遮挡后仍可达（5251 格）；兵营四邻地形全通行。
→ 排除“地形隔断”和“自家围死”。

瞄准变体（同一局、同一批 14 单位、每段 25 决策）：

| 段 | 命令 | 目标格 | 结果 |
|---|---|---|---|
| A1 | ATTACK_MOVE | 兵营外 2 格的通行格 (46,43) | **14/14 前进**，d_min 37→21，mission 2 维持 |
| A2 | ATTACK_MOVE | 逼近到 17 格后再点兵营本格 (44,43) | **继续前进** 17.5→9.5，2–3 单位进入 mission 1（Attack） |
| A3 | ATTACK_MOVE | 远处另一敌建筑 | 也前进（探针 slot 漂移，实际点位与标称不同，仅作旁证） |
| A4 | MOVE | 混战中的兵营本格 | 无位移（部队已被 A3 拉走，无信息量） |

结论（规则）：**从基地远距点建筑“本格”会被引擎静默丢弃；点建筑外一圈的通行格可以整军推进；
逼近到约 17 格内再点本格有效并进入 Attack。** 先前的“重发频率”推断作废——
问题在点击格，不在频率。

修法（`env/native_commander_adapter.py::_attack` 建筑分支，教师与学习器共用同一执行器）：
距目标 >15 格时，把点击格换成建筑外 r=2/3/4 环上**离部队质心最近的真实通行格**
（`_cell_valid`，即玩家在可见建筑周围能看到的同一片地形）；
≤15 格仍点建筑本格。目标仍是同一个 target_slot，观测/掩码/公平性不变。

判据沿用：S1 ≥1/4 局 `enemy_bld_hp` 净降 ≥3000；S2 ≥1/4 局 6000 决策内 win。
修复后 4 臂批（env1/2/3/5，HSJJ_SIEGE=1）2026-10-23 10:58 起跑。

### 第二轮定位：环格被建筑占用（2026-10-23 11:09–11:17，埋点 + 1400 决策批）

第一处修法在真局里**仍然零位移**：埋点后的 env5 在 1025 步报
`attack-building-cell-n36-dmin40-dmed44-c45,45`（36 单位、引擎接受），
但 1050 步 `d_army_med=3.2`、37/38 人仍在家，`enemy_bld_hp` 不动。
即 r=2 环上的 (45,45) 和建筑本格一样被丢弃。探针 A1 能走的是 (46,43)——
差别在于**地形通行不等于格子空着**：`_cell_valid` 只看地形，
r=2 环会落进 3×3 建筑的占位里（(45,45) 就在兵营占位内）。

修法（仍在 `_attack` 建筑分支）：
* 新增 `_blocked_building_cells()`：全图每个在map、非 limbo 建筑的锚点 ±2 盒，
  按 `generation` 缓存；环格必须**既地形通行、又不在占位盒里**。
* 环从 r=3 起（r=2 会压进占位），搜到 r=8，取离部队质心最近的空环格。
* 远近判定由 `d_min > 15` 改为 `d_med > 15`：整组共享一个点击格，
  应按**主力**距离分档，不能被一个前出单位把全军拽去点建筑本格。

验证（1400 决策，4 臂）：env1 1275 步点 `c31,167`（r=3 空环格）→
1350 步 `d_army_med=12.6`、`army_near=12/41`（29 人出门）；env2 点 `c47,46`
后 `d_army_med` 5.0→8.2；env3 `army_near=6/28`。**军队开拔**这一级判据成立。
env5 仍在 1350 步就只剩 1 个兵、基地 8 栋——该臂是兵力被歼，与点击格无关。

正在跑：同一批 S1/S2 判据 × 4 臂 × 6000 决策（2026-10-23 11:25 起跑，
`runs/siege_inst3.log`）。S1/S2 未改：S1 ≥1/4 局 `enemy_bld_hp` 净降 ≥3000；
S2 ≥1/4 局 6000 决策内 win。

### 第三轮：远点击被引擎整组丢弃 → BFS 可达航点（2026-10-23 08:55–09:06）

第二轮的环格修复只在一局里成立。6000 决策批（`runs/siege_env1.out.log`）里，
1275 步 55 人点 `c34,167`（`ok=True cmds=1`），之后 275 个决策
`d_army_med` 一直是 9.5、`army_near=43/55`，`enemy_bld_hp` 不动——
**整组没有一个人迈步**。同一局里 40 人的召回（目标格就在基地旁）
每次都走。所以不是"单位数上限"（40 人可以一起动），也不是坐标编码：
`_enqueue_command` 的槽位 576 字节、最多 128 指针，`_result` 对 seq=0 会拒绝。

判据落到"目的地本身"：`_cell_valid` 只回答地形能不能走，不回答
**寻路能不能到**；引擎对后者是静默丢弃（接单、然后全组回 Guard）。

修法：新增 `_march_cell(tx,ty,units)`——从部队位置中位数出发，
在 `passable × 非建筑占位` 上做 BFS，最远走 `MARCH_CELLS=24` 格，
取"可达且离目标最近"的格子；BFS 只走了 ≤1 格（被围死）或地形表缺失时
回退旧的 `_approach_cell`。按压 reason 末尾加 `-r<reached>` 便于读盘。

单臂验证（env1/arctic，2400 决策，`runs/march_env1.out.log`）：
* 1125 步 34 人点 `c86,211`（`r54`）→ 1200 步 `d_army_med=17.9`、
  `army_near=5/35`（旧行为是 9.5 停住）；
* 1650 步第二次按压 `dmin9 dmed21 c35,167 r611`——**军队真的走到了敌基地 9 格内**。
* 但 25→13→3→1 在 150 个决策内被打光，`enemy_bld_hp` 19280 → 20750（反升）。
  结论：**开拔这一级已修好；"突袭能打掉建筑"没修好**——瓶颈是野战交换，
  不是点击格。

正在跑：S1/S2 判据 × 4 臂 × 6000（`runs/siege_batch_march.out`），判据未改。

### 第四轮：生产教师自己也不打 → 出击门不可达 → 接静态对空（2026-10-23 09:24–09:50）

上一轮 siege 覆盖绕过了教师自己的 `atk_ok`；这一轮把它关掉，用生产教师原门重跑同一
4 臂 × 6000（`runs/prod_*.out.log`）：

* 终局：env1 2272 / env2 1892 / env3 2931 / env5 收尾在 `bld=1 army=2`，**4/4 败，`own_bld=0`**。
* `atk_ok=1` 在 147 条 DEF 记录里只出现 2 次（env1），env2/3/5 为 0；攻击按压 13–27 次，
  基本全是守家反应。**生产教师在这两张图上几乎从不主动出击**。
* 本军战斗力 vs 敌方全部可见机动的峰值：env1 21900/15900=1.38、env3 30400/25050=1.21、
  env2 9200/17900=0.51、env5 10600/16000=0.66；门是 1.5 → 台面上够不着。
* 兵不是没造：money 均值 5.5–7.4k、中盘掉到 1.2–3.2k；mobile 峰值 45/21/51/26。
  是**打光**，不是产能或收入问题（第二车厂 `build-scale` 已在建）。
* 败因分层：env1/env2 的 `foe=` 稳定有 `kirov_airship:3`，基地 `bld 16→1` 时地面
  `enemy_near` 只有 0–3；本地规则表里 GI/Grizzly/Mirage/Prism 的主武器弹丸都不带
  AA seeker（Guardian GI 部署态的第二武器不在本表，**未核实**）。env3 没有基洛夫也
  照样被推平 → 空中是两臂的直接死因，地面交换差是共同问题。

修法（本轮只做第一项）：`_aa_item` 在第一个 Pill Box 之后建 **2 座 Allied Patriot
Missile**（本地规则表：1000 信用点、75 伤害、射程 12、弹丸 `AAHeatSeeker`、前置
`BARRACKS,GACNST`），独立于 `DEFENSE_TARGET` 计数，decide 链新增 `build-aa`。

正在跑：`runs/_aa_probe.sh` 4 臂 × 6000（`runs/aa_batch.out`）。判据：任一臂活过其生产
基线（2272/1892/2931/≤2900）且终局 `own_bld>0`，或首胜；次判据：`build-aa` 落地且
Patriot 立起后 `foe=` 的基洛夫数量下降。

**结果（2026-10-23 09:50–10:00）：判据失败，已撤回。** 两座 Patriot 在 350 步前就立起
（`DAGGER_PROD` 的 bld 列表可见），但 env1 2332（基线 2272，+60）、env2 2001（+109）、
env3 2338（基线 2931，−593），全部在单局噪声内；env2 的 `foe=` 11 次采样里 `kirov_airship`
恒为 3，**没有产生任何对空击杀**。env5 是 teardown 的 `RuntimeError: Event loop is closed`
（exit 6），与本次改动无关，需另修。

规则原文（`ai/data/rulesmd.ini`）：`[RedEye2] Damage=75 ROF=55 Range=12
Projectile=AAHeatSeeker`，`[AAHeatSeeker] AA=yes AG=no Proximity=yes`——爱国者**只能打空、
不能打地**，所以它不是"顺手补地面防御"的便宜选择；击杀为零时就是 2000 信用点的纯沉没成本。
代码已回滚到本轮之前（`py_compile` 通过，`AA_NAMES`/`_aa_item`/`build-aa` 均为 0 处）。

### 第五轮：bc5 先验真局评测 → 3 败，生产头只买矿车（2026-10-23 10:01–10:10）

`--exec learner --model runs/bc5_prior_s2.pt`，4 臂 × 3000，`--ai-difficulty 0 --handicap 0`：

* 终局：env1 1519 / env2 704 / env5 2205，**loss，`own_bld=0`**；env3 到 2250 时兵营在拆、
  `army=0`、基地车已丢，等终局。
* 动作分布（env1 的 306 个样本）：PRODUCE 80、BUILD 187、ATTACK 38、NOOP 1；
  reason 计数 `produce-reinvest:Chrono Miner` 75、`build-defense:Allied Pill Box` 182。
  即 **BUILD 头几乎只修碉堡，PRODUCE 一次都没按**，作战部队永远长不出来。
* 更正（同一轮内自查）：npz 的 `action` 列是**教师标签**（`dagger_commander.py:501-505` 存的是
  `correction`），不是学习者的动作；所以上面的 80 次 PRODUCE 是"教师在这些状态要求买矿车"，
  学习者实际按下的模式看 STEP 行的 `exec=`：ATTACK/BUILD/NOOP，PRODUCE 为 0。

* 掩码不是瓶颈：PRODUCE 在 267/306 个样本里合法（BUILD 同为 267，ATTACK 306）。
  先前"零 PRODUCE"的结论（#99）应按新证据改写为**目标塌陷到矿车**，不是掩码不给。
* 这是 BC 先验在真局里的第一个可归因失败模式，也解释了它为什么比教师更早崩
  （教师至少会买 Grizzly/Prism 并偶尔出门）。

### 第六轮：把 1500-1800 步的败因拆开 → 产能上限（2026-10-23 10:22–）

第四节的生产批（prod_env1，无 SIEGE）逐步复盘，结局不是"没钱/没兵"，是产能封顶：

* `DAGGER_STATE` 1500：`money=7951 mobile=45`，两座车厂 `busy=1 queued=1`
  —— 现金在涨、队列满载，钱**进不去**军队。
* 1700：`atk_val=27300 def_val=15800`，`atk_ok=1 committed=1`，门第一次开；
  `DAGGER_ATK` 目标是 35 格外的 `war_miner`（`tgt=war_miner:1400`，
  `pocket_min=0`），全队 45 辆出发。
* 1750：`army=18`；1800：`army=9`。构成从
  `gi:19,guardian_gi:6,grizzly:9,mirage:4` 掉到 `guardian_gi:5,grizzly:4,gi:4`，
  同窗敌人移动单位几乎没减（`foe` 前四名计数不变），基洛夫到 1800 才进可见列表。
  → 45 个单位在 100 步内被 32 栋建筑的基地火力圈吃掉，不是 Kirov 先手。
* 宏观结论：两座车厂 + 两座精炼厂撑不起那张 6-8K 的银行，军队峰值只有 45，
  而对面基地已 32 栋。`SCALE_TARGET=2` 是那个硬顶。

改动（`env/commander_teacher.py`）：银行 ≥ `SCALE_BANK=5000` 时，扩产档位改为
电厂 3 / 精炼厂 2 / 车厂 4（`SCALE_TARGET_RICH`）；精炼厂不跟着涨，因为钱不是瓶颈。
其他一切不动。

预登记判据（S3 批，`runs/_scale_probe.sh`，4 臂同图 6000 决策）：
1. 主判据：`mobile` 峰值比 prod 基线（45/21/51/26）**提高 ≥30%**，
   且 1500 步时 `money ≤ 4000`（银行确实转成军队）；
2. 次判据：至少一次 `DAGGER_ATK army= ≥60`，至少一臂活过 3000 决策；
3. 结局仍是判据：0 胜则说明产能不是绑定约束，此线停止迭代，不再加车厂。

另：bc5 语料 15009 行里 `hold-no-target`+`scout-visible-map` 占 **74.5%**，
PRODUCE 仅 6.9%；把 NOOP 从掩码里遮掉后 argmax 变成 **SCOUT 79.9%**、PRODUCE 仍 0%。
→ BC 头是"填充动作多数类"塌陷，不是权重旋钮能补的，靠一条 `--mode-weight` 重训
不会解决；要么 DAgger 聚合并按决策类型重采样，要么走 PPO。

**S3 结果（判据先写后跑，18:30–18:47）**：四条臂全部判负，产能线按预登记停止。

| 臂 | 基线峰值 mobile | S3 峰值 | 1500 步银行 | 最大一起攻击 | 结局 |
|---|---|---|---|---|---|
| env1 | 51 | 46 | 2677 | 39 | 3601 步败（基线 2272） |
| env2 | 42 | 34 | —（1363 步已死） | 27 | 1363 步败（基线 1892，更差） |
| env3 | 34 | **54（+59%）** | 233 | 48 | 3267 步败（基线 2931） |
| env5 | — | — | — | — | 开局 `deploy_mcv` 报错 + teardown exit 6 |

* 银行确实被花掉了（env1 2600 步 `money=820`，基线同期 6187），但**军队峰值没涨**；
  env3 产能 +59% 仍然败。判据 2 的 `≥60` 单位一波没有出现（最大 48）。
* 结论：**产能不是绑定约束**。45–54 个单位打不穿 32 栋建筑的基地，问题在交战方式，
  不在产量；再加车厂不再做。
* env2 变差提示：在被打的时候把银行投进车厂会挤掉当场的兵，扩产触发条件（银行≥5000）
  本身也不该在被压制时成立——但因为主判据已否，不再改这一版。

### 第七轮：先验重训只动 mode 类权重（2026-10-23 10:50–）

bc5 的塌陷已定性为填充类多数（`hold-no-target`+`scout-visible-map` 74.5%，
遮 NOOP 后 SCOUT 79.9%、PRODUCE 0%）。本轮只改一个变量：`--no-balance` 之上
给 **mode 头**加逆频率类权重（`--balance-mode`，其余头仍不均衡），配方与 bc5 完全一致
（8 epoch、batch 8、lr 3e-4、`--rule-card none`、三种子 0/1/2、同一 `train_bc5.npz`）。

预登记判据（三种子读均值，任一不过就停）：
1. `in-corpus` 预测 PRODUCE 占比 ≥ 0.5 × 标签占比（标签 6.9% → ≥3.5%）；
2. `inplay`（4 局 1227 行）预测 PRODUCE > 0，且 argmax 不再只剩 BUILD/ATTACK；
3. `top1_mode` 相对 bc5_s2 基线不降（两个 tier 都不降）。
通过后才允许一次 4 臂原生回放；回放判据另写。训练不碰 PPO 门禁（#60 仍等用户决定）。

**第七轮结果：判负（0/3 判据全过不了），BC 权重线在此关闭。**

| 判据 | 要求 | s0 | s1 | s2 | 均值 |
|---|---|---|---|---|---|
| ① in-corpus pred PRODUCE | ≥3.5% | 1.8% | 2.8% | 4.5% | **3.0% ✗** |
| ② inplay pred PRODUCE | >0 且 argmax 非仅 B/A | 0.196 / 0.024 | 0.324 / 0.158 | 0 / 0 | **>0 ✓，argmax 仍仅 BUILD/ATTACK ✗** |
| ③ top1_mode in-corpus / held-out | ≥ bc5 0.465 / 0.439 | 0.453 / 0.427 | 0.419 / 0.378 | 0.423 / 0.392 | **全低 ✗** |

* 唯一亮点：s1 的 inplay1 分布几乎对上标签（BUILD .533/.611、PRODUCE .324/.261、
  ATTACK .144/.124），但单种子；均值口径下 ①③ 不过，不放宽、不跑回放。
* 结论：**mode 类权重能把 PRODUCE 从 0 抬到 2–32%，但代价是总体 top1 下降**；
  根因仍是语料本身 74.5% 是填充类——标签分布没变，任何损失权重都只是重新分配误差。
* 教师侧 S3 的 `SCALE_BANK`/`SCALE_TARGET_RICH` 已按"教师冻结"撤回
  （`env/commander_teacher.py` 回到 `SCALE_ROLES/SCALE_TARGET=2`），py_compile 通过；
  回放脚本 `runs/_bc6_eval.sh` 保留但未运行。`--balance-mode` 作为离线工具保留。
* 下一步只走"改标签分布"（教师填充率）或"越过 BC 直接 RL"两条，二选一需要用户拍板；
  PPO 门禁（#60，需先有 P5 胜）未动。

### 第八轮：PPO 转主线（2026-10-23 19:27 起）

用户解除"先有 P5 一胜才准开 PPO"门禁（理由：教师 0/N，模仿上限即教师）。首臂 c3
按 c2 配方、先验换 `runs/bc5_prior_s2.pt`。

**开跑 3 分钟即发现机械失败并停批重开**：实测学习器只有 **~1.1–1.3 决策/秒**
（移动命令重算寻路把引擎从 ~60 fps 拖到 ~15 fps，每决策 ~14.4 帧），
c2 的 `--max-episode-s 1300` 会在 ~1300 决策截断，判据 #96 必挂。改 `max_episode_s=7000`
（6000 决策 ≈ 75–90 分钟）后于 19:32 重开。

19:35 起加 `_ppo_c3b.sh`（env1/env2，同配方、种子 111/222）——是复制臂不是新实验，
用来给这一配方凑 ≥3 种子并多两次长局机会。两批共 4 臂、每臂 ~3 局、预计 00:35 结束；
训练器每局存 checkpoint。判据仍为 #96–101，面向目标的是 #99（`dec≥6000` 的 `outcome=win`）。
判定脚本 `runs/_c3_judge.sh`（采集器通道、4 臂 × 6000 决策、判据 #108–113）已备好，
等训练结束再跑。奖励核对：终局 ±1.0，战斗塑形 0.25×(敌损−己损)/1000，build bonus 关。

**19:47 首轮长局读数（4 臂，全部 loss，dec 1200–2200）：**

| 臂 | 局 | dec | 结局 | modes（要点） |
|---|---|---|---|---|
| env3 | ep1 | 1440 | loss | ATTACK 887 / BUILD 117 / PRODUCE 63 |
| env3 | ep2 | 1454 | loss | ATTACK 668 / NOOP 243 / BUILD 130 |
| env4 | ep1 | 1545 | loss | SCOUT 419 / NOOP 581 / ATTACK 317 |
| env4 | ep2 | 1234 | loss | NOOP 584 / SCOUT 362 / ATTACK 138 |
| env1 | ep1 | 2187 | loss | ATTACK 709 / NOOP 592 / SCOUT 472 |
| env2 | ep1 | 1377 | loss | NOOP 516 / ATTACK 386 / SCOUT 347 |

* 更新健康（ep≥2 起 `approx_kl` 0.002–0.006、`clip_frac` 0.03–0.06、`ent` 1.1–1.3）；
  ep1 的 `pi=0` 是 `--value-warmup-episodes 1` 的正常形状，不是没训练。
* **#96 按字面判负**（median dec < 5000），但败因是**真终局**不是截断：策略在 1200–2200
  就死，c1 那种“决策上限截断”没有重现。不能因此把 #96 记成通过。
* **env3 的 1400 步弧线给出具体败因**：bld 5→17/20（教师只到 ~9），钱在 step 400 前被
  建筑吃干（2155→400→0），军队峰值 34–39（低于教师 45），随后 600 步内掉到 9–15，
  基地 16→8。即**过度建造挤掉军队、再把小股部队添油**——与 bc5 先验 in-play
  BUILD 预测偏高（0.536）一致，不是产能问题。
* 每局 5–9 分钟（真终局），300 分钟/臂可出 30–50 局；这是真正能出梯度的局数规模。

**19:52 第二批读数（4 臂 × 约 2 局 = 7 局，全负）**：新增 env2 ep2 dec=944（batch 内最短），
其余同表。合并来看 7/7 loss、dec 944–2187、0 win；`rej` 2%–11%（env3 ep2 167、env1 243
为最高），`acc` 低于 `dec` 的那部分命令没有落地，胜率判读时要记住不是全量执行。
四臂仍在跑（4 个 gamemd 存活），每局落盘 checkpoint，批界 300 min（约 00:32–00:35 收）。
**下一步（批结束后，单变量）**：先 `grep "PPO_EPISODE "` 读全量；若出现 win → `runs/_c3_judge.sh`
（#108–113）；若仍 0 胜且同一步数 bld 仍 ≥15 → 只改 BUILD 头一个变量（建造惩罚/掩码约束，
不与扩产混批），这是 bc5 先验 BUILD 预测偏高 0.536 的直接对应项。

### 第九轮：γ=0.995 把胜负信号折成 1.5‰，c3 中途停批换 γ（2026-10-23 20:25）

20:21 全量读数 **22 局、0 胜**（env3 4、env4 6、env1 5、env2 7）。真正的新信息不是 0 胜，
而是**策略在朝"不打仗"漂移**：

| 臂 | 局序（ATTACK% → NOOP%，dec） |
|---|---|
| env2 | 29.1→38.9 / 1377 · 13.1→40.1 / 944 · 11.7→41.5 / 975 · 7.3→51.2 / 1116 · 7.8→50.7 / 1308 · 5.5→53.8 / 1327 |
| env3 | 64.3 / 1440 → 51.9 / 1454 → 86.7 / 2740 → 24.2 / 1653（抖，不单调） |
| env4 | ATTACK 11.5–31.1，NOOP 37.6–48.5 稳定占优 |
| env1 | 73.1 / **1292**（ATTACK 最高的一局死得最快） |

**根因是算术，不是猜测**：`env/ra2_env.py` 里唯一的非 shaping 奖励是终局 ±1.0（行 815/819/829/833），
而 c1→c3b 每一份 PPO 脚本都传 `--gamma 0.995` ⇒ 在这些局真实达到的步数上
`0.995^1300 = 1.5e-3`、`0.995^2200 = 1.6e-5`；同期 per-decision 战斗 shaping ≈ −0.011/dec
（−15 ÷ 1300）。**赢/输在目标函数里几乎不存在，把 shaping 做到 0 的最便宜办法就是别开火** ——
上表 env2 的单调塌陷就是这个梯度的形状；env1 ep5 反而是反例佐证（ATTACK 73% ⇒ 1292 步就死）。

处置（符合"批中证明机械性缺陷就停批"的规矩）：20:23 停 c3/c3b（杀 10 个 bash 驱动 + 4 个训练进程 +
4 个引擎，验证 gamemd=0，隧道 50001–50004 未动），20:26 开 **γ 同批 A/B**
`runs/_ppo_c4.sh`（verdicts **#230–235**）：`env3 911 0.999 / env4 912 0.999 / env1 913 0.995 / env2 914 0.995`，
其余参数逐字照抄 c3（init `bc5_prior_s2.pt`、units 8、diff 0、handicap 0、dlimit 6000、maxep_s 7000、
epochs 2、mb 64、lr 3e-5、lam 0.95、clip 0.2、ent 0.001、bc-kl 0.1、warmup 1、`RA2_REWARD_BUILD_BONUS=0`），
240 min/臂。**γ 是命令行参数，所以这一批没有碰 env/**；0.999 下终局值 `0.999^1300 = 0.27`，可见。
两臂对照的意义在于共享同一晚的 CPU 争抢，不是"今晚 vs 上周"。

诚实记录两点：long1 的 γ=0.999 只存在于任务 #18 的标题里，脚本已不在 `runs/`，**未核实**，
0.999 臂要靠自己数字说话；`#96` 按字面仍判负（无臂达到 median dec ≥5000），停批不改变这个结论。
判据 #230 特意写成双向：若 0.999 臂也塌陷、0.995 对照也塌陷 ⇒ γ 不是驱动因素，
下一批改的是 shaping 权重（`REWARD_COMBAT_SCALE` / `REWARD_OWN_LOSS_WEIGHT`），不许再往 γ 上加码。

### 第十轮：自我推翻"ATTACK 塌陷"，改用回报配比（2026-10-23 20:42）

用 `runs/_c4_read.py`（斜率 + first3/last3 + 全臂合并，替换"手抄六个数看形状"）重算 c3+c3b 全 23 局：
**塌陷不成立** —— ATTACK 份额斜率 `env1 = +8.64 pp/局`、`env4 = +1.83`、`env2 = −0.68`（且 ep7 弹回 29.1%）。
20:20 我写的"策略在系统性学会不开火"是**单臂六点**读出来的错觉；停批的理由只剩 γ 算术，ATTACK 曲线必须撤回。

站得住的算术（实测，不是估计）：23 局平均回报 **−16.46**，终局固定 −1.0 ⇒ **shaping 累计 −15.46 = 15.5:1**。
再叠 γ：0.995 下终局现值 `0.995^1300 = 1.5e-3`、shaping 现值 ≈ −2.2 ⇒ 权重 6.8e-4；
0.999 下 0.27 vs −8.0 ⇒ 0.034，**改善约 50×，仍未反超**。
⇒ 只改 γ 不足以让胜负主导；真正对应这一条的旋钮是 **`RA2_REWARD_COMBAT_SCALE`（环境变量，`ra2_env.py:44-47`）**，
不用改 env/ 就能把 shaping 从 −15.5 压到 −1.5 甚至 −0.15。

c4 首两小时读数（20:41）：γ=0.999 臂 2 局（dec 1177/1308，return −14.61/−14.67）、
γ=0.995 臂 4 局（return −13.79 组均值），**过早点，不作判读**；两条件 shaping/outcome 仍 13.6–13.8:1，
说明 γ 单改确实没有动到配比（与上面的算术一致）。

`runs/_ppo_c5.sh` 已备好（verdicts **#236–241**，**必须等 c4 结束再开**，4 实例 CPU 绑定）：
γ 固定 0.999，`RA2_REWARD_COMBAT_SCALE` 四档 `0.25 / 0.025 / 0.0025 / 0.0`，其余参数与 c3 逐字相同。
#236 是边界检查：0.0 臂的 episode 回报必须落在 [−1.3, −0.5]（终局 ±1 + 未缩放的 idle 罚），
若它还显示 −14 说明环境变量没传进奖励函数，整批结论作废、先修传递再跑。

### 第十一轮：c4 判 γ 无差异（n=46），转 c5 回报配比（2026-10-23 20:35 起）

c4 跑到 **46 局**时被**会话重载带走**（wrapper 无 DONE 行、四臂都停在 episode 中途、进程归零；
detached 子 shell 起的批没有跟踪句柄 —— 以后一律用受跟踪的后台任务起批）。已有读数足够判 #230：

| 条件 | 臂 | 局数 | 胜 | mean return | shaping/outcome | ATTACK first3→last3 |
|---|---|---|---|---|---|---|
| γ=0.999 | env3/env4 | 22 | **0** | −16.80 | 15.8 : 1 | 43.6→44.2 / 18.4→22.9 |
| γ=0.995 | env1/env2 | 24 | **0** | −15.54 | 14.5 : 1 | 无塌陷（斜率 −0.68…+8.64） |

⇒ **γ 不是驱动因素**（配比几乎没动，行为分布也无可辨差异），按 #230 逃生条款停止在 γ 上加码。
这条同时再次确认 20:20 那个"ATTACK 塌陷"是单臂噪声，不是机制。

**c5 已开**（`runs/_ppo_c5.sh`，20:35 前 preflight OK、四臂都在 PPO_STATE）：γ 固定 0.999，
`RA2_REWARD_COMBAT_SCALE` 四档 `0.25(对照) / 0.025 / 0.0025 / 0.0`，4 实例并发，240 min/臂，
判据 #236–241（#236 是传播边界检查：0.0 臂回报必须 ≈ −1）。预期 0.025/0.0025 档把 shaping
从 −15 压到 −1.5/−0.15，使终局 ±1 成为主导项——这是第一次让"赢"在目标函数里真的算钱。

**留一个待决张力（现在不动）**：#237 要求胜局 dec ≥3000，而 #95 当年写成"胜局必须 step ≥6000"。
若策略真的能在 2000 步内打死 easy AI，那是**战术胜利**而不是 build4 那种"700 步猝死"；
届时要不要给 #95 加"或 outcome=win 且终局由引擎判定"的例外，需要显式重议，不能顺手放宽。

### 第十二轮：#236 是我判据写错（终局是 ±10 不是 ±1）；真瓶颈是敌方宏观（2026-10-23 21:50）

c5 跑到 38 局时 #236 报警：0.0 档回报 −10.00，不在我写的 [−1.3, −0.5]。查代码发现**我的假设错了**：
`ra2_env.py:48-49` `REWARD_WIN = 10 / REWARD_LOSS = −10`（环境变量可覆盖），终局出口
`_terminal_outcome()`（587-590）返回的就是 ±10；`_shape` 里那两处 −1.0（815/829）只走旧的无 terminal_seq 兼容路径。
用 ±10 重算四档 shaping：**0.25 → −6.55、0.025 → −0.57、0.0025 → −0.07、0.0 → 0.00**，
与档位完全成比例 ⇒ **环境变量传递正常，是我给 #236 的合格带写错了，这批因此被误停**（38 局）。

连带更正：20:42 写的"shaping/outcome = 15.5:1、终局被淹没"**作废**。默认档下终局 ±10 对 shaping −6.55，
**outcome 本来就是较大的项**（1.5:1）。c4 的 γ 批、c5 的配比批都在解一个不存在的问题：
- c5 四档 38 局 **全 0 胜**（9/10/8/11 局），ATTACK 份额无塌陷（0.0 档斜率 −0.07、0.0025 档 −2.18）⇒
  **shaping 强度不是绑定约束**，把战斗奖励压到 0 也不会赢。

真正看得见的瓶颈在**敌方宏观**（离线挖 target25_env3 现有日志，未跑新局）：
| step | 我方 army | 敌方 units | 敌方 bld | 敌方 bld HP |
|---|---|---|---|---|
| 0 | 16 | **25** | 6 | 4650 |
| 1000 | 29 | 56 | 23 | 15850 |
| 2000 | 14 | 57 | **38** | 27000 |

敌方在开局就有 25 单位/6 建筑，2000 步内长到 57 单位/38 建筑；我方（规则教师）峰值 29。
**不是打不过，是造不过**——4 倍建筑、2 倍人口。教师与学习者都 0 胜，因为两者都被同一堵宏观墙挡住。
下一批的方向因此不是奖励，而是**经济/产能规模化**：先查清我方产能上限（矿车数、精炼厂数、车厂数、
银行去向）与敌方 38 建筑的扩张速度差，再决定改哪一条（仍单变量）。

方法教训（写进记忆）：**判据里出现"应当等于某个绝对量"时，先从代码把该量的定义读出来再写**；
#236 的 −1.3/−0.5 是从"终局 ±1"的旧印象推的，代价是一次误停批。

### 第十三轮：经济规模化 econ1（#242–247，2026-10-24）

第十二轮把方向指到经济/产能，但**产能这一侧已经被 S3 探针否掉一半**：18:30 的 `_scale_probe.sh`
（bank≥5000 时允许第 3 电厂 + 4 车厂）结果是 bld 16→18、银行在 2400 步被花到 8，
军队峰值 33 与基线相同 ⇒ **车厂数不是上限，钱才是**。所以本轮只动收入侧。

读码确认的两条硬上限（`env/commander_teacher.py`）：
- `MINER_CAP = 4`（848）：我方矿车最多 4 台；
- `SCALE_TARGET = 2`（52）+ `SCALE_ROLES = (-1,-6,-2)`：电厂/精炼厂/车厂各最多 2 座。

算术：教师注释里实测**每台矿车 ~1.8 credits/decision**，4 台 = 7.2/decision，
一辆 Grizzly 700 ⇒ **约 97 决策一个坦克**；敌方 25→99 单位用 3600 步，约 **1 个/40–60 决策**。
我方产能只有对方的一半到三分之二，这正是"造不过"的量化含义。

改动（单变量，默认值逐位不变）：
- `MINER_CAP = int(os.environ.get("RA2_MINER_CAP", "4"))`；
- 精炼厂目标由矿车数派生 `max(2, ceil(MINER_CAP/2))`（一个码头带两台矿车），
  电厂/车厂仍为 2。默认 4 ⇒ 派生值 2，与旧行为完全一致。

批 `runs/_econ1.sh`：4 臂 = 2 图 × 2 档，6000 决策，其余参数逐字照抄 S3 探针。
`env1 arctic` / `env2 dry_heat` 用 `RA2_MINER_CAP=4`（同批对照），
`env3 arctic` / `env5 dry_heat` 用 `RA2_MINER_CAP=10`（派生 5 精炼厂）。

预登记判据：
- #242 主判据：放大臂的**军队峰值** ≥ 45（基线峰值 33，+36%）。达到 ⇒ 收入是绑定约束，下一步是
  把该规则固化进教师并按新配方重采；未达到 ⇒ 收入不是绑定约束（钱进了队列/掩码/建筑），转查支出侧。
- #243 支出侧读数：放大臂在 step 2000 的 `miners=` 期望 ≥ 8、`refineries=` ≥ 3；
  若 miners 停在 4–6，说明购买链没跟上（`_first_miner` 的 1400+1000 储备门或掩码），不是产能不够。
- #244 银行读数：放大臂 step 2000 的 money 不应长期 >8000（有钱不花 = 支出侧坏），也不应恒 <300
  （收入仍不够）；两图分开报。
- #245 存活：放大臂终局 step ≥ 基线同图 ×1.3。
- #246 对照臂必须复现基线形态（峰值 30–36、1200±300 步出现整军被歼），否则同批对照失效，结论作废。
- #247 双向：若放大臂赢得任何一局 ⇒ 经济是主线，直接按该配方重采语料；若四臂全 0 胜且峰值无差
  ⇒ 返回第十二轮的"整军深突进"路线（交战侧），不再加码经济。
- 时延：4 臂并发，6000 决策约 13–20 分钟（S3 实测 12.7 分钟，但多数臂提前死）。

### 第十四轮：econ1 读数 —— 收入确实是约束之一，但只买到 2.7× 存活（2026-10-24 14:10）

13:56:51 起 4 臂，14:08:23 全部结束（11.5 分钟）。**3/4 臂可用**：
`env3 arctic cap=10` 根本没进对局，卡在开局（`deploy_mcv: RuntimeError`、`place_attempts={}` 恒空），
这是实例级开局 limbo 自锁，与本次规则改动无关，arctic 放大臂缺失。

| 臂 | 图 | cap | 结果 | 峰值 army | 结局步 |
|---|---|---|---|---|---|
| env1 | arctic | 4 | loss | 28 | 3154 |
| env2 | dry_heat | 4 | loss | 15 | 826 |
| env5 | dry_heat | **10** | loss | **29** | **2218** |
| env3 | arctic | 10 | 开局自锁 | — | — |

同图对照（dry_heat）：**存活 826→2218（×2.7）、峰值 army 15→29（+93%）、0 胜。**
经济确实按设计起效：`miners` 峰值 11、`refineries` 4（目标 5 没建成，因为基地先被推平）。

判据逐条：
- **#242 主判据未达**：峰值 29 < 45。⇒ 收入是约束之一但不是全部。
- **#243 达到**：step 1000 已 miners=8、refineries≥3，购买链跟得上。
- **#244 半达成**：1500 步前银行在 3–8K 正常周转（在花）；1500 步后涨到 17K，原因是
  `bld` 从 17（@1500）崩到 9（@1650）、7（@1800），**没有厂可造了**，不是"有钱不花"。
  这条排掉了"支出侧坏了"的假设。
- **#245 达到**（×2.7 ≥ 1.3）。
- **#246 对照有效**：同图控制臂峰值 15、826 步死，与历史上该图形态一致。
- **#247 双向**：四臂全 0 胜，但峰值有差 ⇒ **经济方向成立、不充分**；下一变量转防御/交战侧。

放大臂的真实死法：1500–1800 步之间建筑 17→7、敌方 71→83 单位，基地被推平；
之后银行才涨到 17K（无厂可造），军队停在 29 直到 2218 步被清场。
交战损失明细（env5 终局 `foe=`）：**conscript 34、flak 6、rhino 5、miner 4**——敌方以步兵为主。

下一批（单变量）：`DEFENSE_TARGET` 4 → 8（静态防线加倍），底坐用已验证的 `RA2_MINER_CAP=10` 配方，
2 图 × 2 档。预登记判据：静态防线翻倍后 `enemy_near` 峰值应下降、基地被推平的时间应推迟 ≥30%；
若 1500 步时 bld 仍 <12，则静态防线对 70+ 的步兵潮无效，转"军队留家"的召回策略。

def1 批次登记（#248–253）：`runs/_def1.sh`，4 臂同批，`RA2_MINER_CAP=10` 全臂共用，
唯一变量 `RA2_DEFENSE_TARGET`：

| 臂 | 图 | def_target |
|---|---|---|
| env1 | arctic_circle | 4 |
| env2 | dry_heat | 4 |
| env3 | arctic_circle | 8 |
| env5 | dry_heat | 8 |

- #248 主判据：def=8 臂**基地被推平时刻**（首次 `bld < 12` 的 step）比同图 def=4 臂晚 ≥30%，
  或 `enemy_near` 峰值下降。达到 ⇒ 静态防线是有效杠杆，继续加（并考虑防线位置）。
- #249 反判据：若 1500 步时 bld 仍 <12 且 `enemy_near` 峰值无差 ⇒ 静态防线对 70+ 步兵潮无效，
  转"军队留家"召回策略，不再加防御数量。
- #250 军队读数：def=8 把 4×500 信用从军队挪走，峰值 army 不应低于同图 def=4 臂的 85%。
- #251 结局：任一臂胜 ⇒ 直接按该配方重采语料；四臂全 0 胜不影响 #248/#249 的方向判断。
- #252 实例门：env3 上一批开局 limbo 自锁（`deploy_mcv: RuntimeError`、`place_attempts` 恒空）；
  若本批重现，记 `DEF_OPEN_FAIL env3` 并在读数中剔除该臂，不重复重跑同实例超过一次。
- #253 对照：def=4 两臂必须复现 econ1 形态（arctic ~3150 步、dry_heat ~2200 步且 bld 在 1500–1800 崩），
  否则同批对照失效。

### 第十五轮：def1 读数 —— 静态防线无效；真正的下一道墙是「产能 < 收入」（2026-10-24 15:15）

15:04:37 起 4 臂，15:14:14 结束（9.6 分钟）。**四臂全 0 胜**：

| 臂 | 图 | def | 结局步 | 峰值 army |
|---|---|---|---|---|
| env1 | arctic | 4 | 2464 | 36 |
| env2 | dry_heat | 4 | 1872 | 34 |
| env3 | arctic | 8 | 2592 | **94** |
| env5 | dry_heat | 8 | 1378 | 30 |

- **#248 未达**：同图 arctic 2464→2592（+5%），dry_heat 1872→1378（**−26%**）。
- **#249 触发**：静态防线对 70+ 步兵潮无效，不再加防御数量；def 恢复 4。
- **#253 对照部分失效**：dry_heat 同配置（cap10/def4）在 econ1 是 826 步、本批 1872 步
  ⇒ **同配置单局间有 2.3× 抖动**，后续判据必须用机械读数（money/mobile/bld 的时间序列），不能用结局步。
- 注意 env3 峰值 army=94：这批 env3 没有再卡开局，而且军队冲到 94（但基地仍被推平）。

**真正的读数来自 env1 的经费曲线**（arctic, cap10, def4）：
step 1500 `money=20610 mobile=42`、step 1800 `money=23260 mobile=47`、step 2100 `money=25625 mobile=33`。
即 **step 1500 起银行每 100 步涨 ~900，而军队只以 ~1 单位/60 决策增长** ⇒
两座车厂的产能慢于收入，钱在银行里堆到 2.5 万；1800 步基地被推平后这些钱既买不到兵也修不了厂。
这解释了 S3 探针为什么"4 车厂没用"——那次银行始终没到 5000，扩产规则从未触发；现在银行有 2 万+，条件才具备。

下一批 `fac1`（#254–259）：`RA2_MINER_CAP=10` 全臂共用，唯一变量 `RA2_FACTORY_TARGET` 2 → 4。

| 臂 | 图 | factory_target |
|---|---|---|
| env1 | arctic_circle | 2 |
| env2 | dry_heat | 2 |
| env3 | arctic_circle | 4 |
| env5 | dry_heat | 4 |

- #254 主判据（机械读数，抗抖动）：放大臂在 step 1800 的 `mobile` ≥ 55（对照 47），
  且同 step 的 `money` 低于对照（钱转成了兵）。
- #255 反判据：若 step 1800 `mobile` 与对照差 <10% 且 `money` 仍 >18000 ⇒ 车厂不是限制
  （可能是 `ARMY_CAP=60` 先卡住），下一变量转 `ARMY_CAP`。
- #256 建筑读数：放大臂 `bld` 在 step 1200 前应 ≥ 对照 +2（4 座车厂要真的立起来）；
  若 `bld` 没变，是放置/前置失败，不是产能问题，先查 `PLACE_DBG`。
- #257 电力核对：5 精炼厂 + 4 车厂 + 2 电厂是 360/400，若出现掉电需在状态行补电力读数（本批先记不修）。
- #258 结局：任一臂胜 ⇒ 按该配方重采；四臂全 0 胜只否定"产能是唯一限制"，不否定方向。
- #259 噪声声明：每格 n=1，只认 #254 的机械读数；结局步不作为判据（见 #253）。

### 第十六轮：fac1 读数 —— 车厂扩编从未执行（2026-10-24 15:25）

15:15:18 起，15:23:44 结束（8.5 分钟），四臂全 0 胜。

| 臂 | 图 | factory_target | step1800 mobile | step1800 money |
|---|---|---|---|---|
| env1 | arctic | 2 | 39 | 22659 |
| env3 | arctic | 4 | 32 | 18859 |
| env2 | dry_heat | 2 | 10（1200 步） | 10900 |
| env5 | dry_heat | 4 | 13（1500 步） | 15675 |

- **#254 未达**（32 < 55），**#255 触发**，#256 未达。
- **#256 的答案在 `DAGGER_PROD` 的 `bld=` 里**：step 1000 / 1200 / 1400 四臂一律
  `wf=1`（War Factory 只有 1 座），`fac=2 busy=2 queued=2`（两条生产线的快照，不是四条）。
  目标设成 4 也从来没建出第二座。
- 机制：`SCALE_ROLES = (-1, -6, -2)` 按 **电厂 → 精炼厂 → 车厂** 顺序推进，
  精炼厂目标由 `MINER_CAP=10` 派生为 5；env1 到 1400 步才 4 座精炼厂、永远没到 5，
  **车厂那一步在整个对局里从未被执行**。env3 到 1400 步刚凑满 5 座精炼厂，那时基地已在崩。
  不是产能不足，是扩编规则自己把车厂挡在后面。

下一批 `ref1`（#260–265）：全臂 `MINER_CAP=10`、`FACTORY_TARGET=4`，
唯一变量 `RA2_REF_FOLLOWS_MINERS`——精炼厂目标改为 `max(2, min(5, ceil(standing_miners/2)))`，
即只有真有矿车要卸货才补码头。

| 臂 | 图 | ref_follows_miners |
|---|---|---|
| env1 | arctic_circle | 0 |
| env2 | dry_heat | 0 |
| env3 | arctic_circle | 1 |
| env5 | dry_heat | 1 |

- #260 主判据（机械读数）：动态臂 step 1200 的 `wf` ≥ 2（对照恒 1）。
  达到 ⇒ 顺序阻塞成立，车厂扩编开始运转，继续看 #261。
- #261 产能结果：动态臂 step 1800 `mobile` ≥ 55 且 `money` < 对照。
- #262 反判据：若 `wf` 仍为 1 ⇒ 不是顺序问题，是车厂条目的 `_already_producing`/合法性/放置被挡，
  转查 BUILD 的落地（`PLACE_DBG` + `pressed` 名字）。
- #263 精炼厂代价：动态臂 `refineries` 应随 `miners` 增长（6 矿车时 ≥3），
  若 ≤2 且矿车 >6，说明码头不足，收入也会掉——此时该回退到"固定 3 座"。
- #264 结局：任一臂胜 ⇒ 按该配方重采语料；四臂全 0 胜只否定"产能是唯一限制"。
- #265 噪声：每格 n=1，只认 #260 的机械读数与 `DAGGER_STATE` 时间序列，不看结局步（见 #253）。

### 第十七轮：ref1 读数 —— 顺序阻塞成立，但"能打仗"从未发生（2026-10-24 15:34）

15:25:32 起，15:34:32 结束（9 分钟），四臂全 0 胜。

| 臂 | 图 | ref_follows_miners | 结局 | step1200 wf / ref |
|---|---|---|---|---|
| env1 | arctic | 0 | 1963 步败，己方建筑 0 | 1 / 3 |
| env2 | dry_heat | 0 | 2366 步败 | 1 / 2 |
| env3 | arctic | 1 | 1525 步 `deploy_mcv: RuntimeError` 断连，无终局 | 0 / 0 |
| env5 | dry_heat | 1 | 1610 步败 | 1 / 1 |

- **#260 未达**（动态臂 wf = 0、1，不是 ≥2），**#262 触发**：不是"等精炼厂"的顺序问题，
  车厂条目本身到 1200 步还没落地（#268 把这件事与交战修正绑进同一批）。
- env3 是引擎中途断连（`deploy_mcv: RuntimeError` → connect failed），
  末尾的 `Event loop is closed` 只是收尾噪声，不是启动崩。
- **真正的新事实不在产能，在交战**：env1 `DAGGER_DEF` 的 `enemy` 1200 步 50 头、
  1800 步 62 头，而 `army` 44 → 3；全批 `DAGGER_ATK` 只有 19 行，
  `why=repeat-hold cmds=0` 占绝大多数，`atk_ok=1` 在 40 次采样里一次没有。
  买兵规则（钱 ≥400 且 army<60）几乎每个决策都为真、且排在攻击/防御之前，
  于是"造房子 + 买兵"吃掉了所有决策时隙 —— 产能再高也只是给对面送经验。

### 第十八轮：doctrine1 —— 建造/交战时间片 + 比例扩编（预注册 #266–271，2026-10-24 15:40）

一次只改方向、不改单点：三处同批落地（`env/commander_teacher.py`）。

1. **时间片**：`RA2_COMBAT_PERIOD=2` —— 有交战条件时，奇数决策优先打（`attack-field` /
   近身 `attack-raider`），偶数决策造/买；无敌人时计数不参与，旧行为不变。
2. **聚焦**：`RA2_ENGAGE_CELLS=30`、`RA2_FIELD_HOLD=150` —— 30 格内的敌单位、
   兵力 ≥8 且价值比 ≥1.0 才出门；目标锁 150 帧，避免每决策换目标把伤害摊平。
   深突进收窄（`DEEP_THREAT_CELLS=10`）保留，避免"一个岗哨钉死 30 人军团"的旧 bug。
3. **扩编**：`SCALE_ROLES` 改为按 `standing/target` 比例排序，不再固定 电厂→精炼厂→车厂；
   目标 2 电厂 / 3 精炼厂 / `RA2_FACTORY_TARGET=2` 车厂（rulesmd 自己的 AI 比例形状）。
   这条对所有臂生效，不与交战开关混在一起。

| 臂 | 图 | doctrine | 环境 |
|---|---|---|---|
| env1 | arctic_circle | 1（时间片/聚焦/锁目标全开） | MINER_CAP=10 FACTORY=2 REF_FOLLOW=0 |
| env5 | dry_heat | 1 | 同上 |
| env2 | dry_heat | 0（三开关 = 0） | 同上 |
| env3 | arctic_circle | 0 | 同上 |

4000 步，`--exec teacher --sample-every 8 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0`。
判据（改前定死，跑完不放松）：

- **#266 交战机械读数（主判据）**：doctrine 臂 env1、env5 各自在 step ≤2500 内，
  `DAGGER_DEF` 的 `enemy` 至少一次比本局峰值低 ≥10；且 `DAGGER_ATK` 出现 `cmds=1`
  （`why` 非 `repeat-hold`）。n=1，只认机械读数。
- **#267 军队存活**：doctrine 臂 `army` 峰值 ≥40 且 step 2500 时 ≥10（0/个位数 = 整军被歼）。
- **#268 扩编顺序**：四臂在 step 1500 前 `wf ≥ 2`（ref1 四臂恒 ≤1）。未达 ⇒ #262 未结，
  转查 BUILD 落地（`PLACE_DBG` + `pressed`），不再加新规则。
- **#269 反判据**：若 doctrine 臂 `enemy` 从不下降 ≥10 且 `attack-field` 从不出现，
  ⇒ 瓶颈不是"交战让位给买兵"，而是 ATTACK 命令落地/路径本身，回查 `DAGGER_ATK ok/cmds`。
- **#270 结局**：任一 doctrine 臂胜 ⇒ 该配方成立，按它重采语料；
  四臂全 0 胜只否定"交战频率是唯一限制"，不否定 #266 的读数。
- **#271 噪声与早死**：每格 n=1，不看结局步数；env3 上次 1525 步断连，本批放在对照臂；
  若 doctrine 臂在 2500 前死亡，该臂读数作废、单独重跑。

### 第十九轮：doctrine1 读数 —— 第一次真正打到对面（2026-10-24 15:57）

15:42:21–15:56:51（14.5 分钟）。

| 臂 | 图 | doctrine | 结局 | enemy_bld 轨迹 | 我方 army |
|---|---|---|---|---|---|
| env1 | arctic | 1 | **4000 步无终局，己方 bld=18** | 6→40→20，enemy_yard 1→0，hp 22700→13750 | 15→56，atk_ok 2450 起 =1 |
| env5 | dry_heat | 1 | 1460 步败 | 22→53 | 49→0 |
| env2 | dry_heat | 0 | 3792 步败 | 45→37 | 38→6 |
| env3 | arctic | 0 | 2247 步败 | 20→32 | 26→1 |

- **#266 成立（env1）**，但要用强读数：`enemy_bld` 40→20、`enemy_bld_hp` 22700→13750、
  `enemy_yard` 1→0 —— 全工程第一次把对面基地拆掉。字面判据（峰值-current≥10）
  在 3/4 臂都成立（含对照 env2 的 500 步噪声），**本身不区分**，只能作辅助。
- **#267 成立（env1）**：army 峰值 56，2500 步 33，3950 步 56，atk_ok=1。
- **#268 成立 3/4**：step1500 `wf=2`（env1/env2/env3），env5 在 1460 步已死 → 该格作废。
  车厂第二次落地是全工程首次，比例扩编这条路走通了。
- **#269 由 env5 触发**；**#270 无胜**（env1 是首个活满 4000 步的臂）；**#271 env5 读数作废**。
- env1 仍无终局：4000 步时 army 56 vs 敌 38，敌方建筑 20 座、车厂已毁 —— 需要更长的局看能否收尾。

**env5 败因（`DAGGER_DEF` 的 own/foe 直接可见）**：step 1200 我方 49 人
（GI 27 / Guardian GI 9 / Grizzly 9 / IFV 4）**全部挤在基地格**（army_near=48），
对面是 Kirov 3 / Crazy Ivan 3 / Apocalypse 2；到 1400 我方 0，敌方单位数 38→40，
**一个都没换掉**。这不是产能问题、也不是开火频率问题（时间片已经让 ATTACK 落地），
是"整军站在一个格子上、没有对空优先级"：Kirov 炸弹 + Ivan 炸弹对步兵簇是成片杀伤，
Apocalypse 又扛住了 GI 的还击。防空规则（GI/Guardian GI/IFV 都能打空）从未被优先选中。

### 第二十轮：防空优先 + 防线铺开（预注册 #272–277，2026-10-24 16:20）

改动（同批，方向级）：① 基地圈内的目标选择先打**飞行单位**（Kirov 是成片杀伤源），
再打地面；② DEFEND 不再把整军钉在基地中心一格，改为在基地周围 3 个可通行格轮换驻点。

| 臂 | 图 | 改动 | 步数 |
|---|---|---|---|
| env1 | arctic_circle | doctrine + 防空/铺开 | 8000 |
| env5 | dry_heat | doctrine + 防空/铺开 | 4000 |
| env2 | dry_heat | doctrine + 防空/铺开 | 4000 |
| env3 | arctic_circle | doctrine（旧防线，对照） | 4000 |

- **#272 防空生效**：env5/env2 在 step 1600 时 `army ≥ 25`（本批 env5 为 0），
  且 1200→1600 之间 `enemy` 至少下降 3（Kirov 被打下来）。
- **#273 铺开生效**：env5/env2 的 `army_near/army` 在 1200 步 < 0.8（本批 48/49 = 0.98）。
- **#274 arctic 收尾**：env1 8000 步内出现 `DAGGER_TERMINAL ... verdict=win`；
  未胜则 `enemy_bld ≤ 10` 且 `own_bld ≥ 10`（压制成立但收不了尾，另立项）。
- **#275 反判据**：env3（旧防线）若反而活得比 env5 久，说明改动没打到点上，
  回查 `DAGGER_ATK` 里防空目标是否真的被选中（`tgt`/`reason`），不再加规则。
- **#276 结局**：任一臂胜 ⇒ 该配方进入重采；全 0 胜只否定"防空+铺开是最后一环"。
- **#277 噪声**：每格 n=1，只看机械读数；env5/env2 同配置双图算一次方向验证，不算 A/B。

### 第二十轮：defense1 读数 —— 防空/铺开是反向的，已回退（2026-10-24 16:14）

16:00:16–16:14:27（14 分钟）。

| 臂 | 图 | 配置 | 结局 | 关键读数 |
|---|---|---|---|---|
| env1 | arctic | 防空+铺开 | **3268 步败** | 3000 步时 bld=1、army=2、enemy_bld=46 |
| env5 | dry_heat | 防空+铺开 | 1163 步败 | 1000 步 army=0（比上一批 1460 更早） |
| env2 | dry_heat | 防空+铺开 | 1962 步败 | 1500 步 army=12 |
| env3 | arctic | **旧防线对照** | 3738 步败 | 2500 步 bld=19 army=36 enemy_bld=45 atk_ok=1 |

- **#272 未达**（env5 army@1600=0，env2=12<25）；**#273 未达**（`army_near/army` 0.82–0.86，没有铺开）；
  **#274 未达**（env1 在 3268 步败）。
- **#275 触发**：同图对照 env3（旧防线）活到 3738 步、2500 步还有 36 人且 atk_ok=1，
  比处理的 env1（3268 步）更好。**两个改动都是负向的，不是"没打到点上"，是打反了。**
- 机制上说得通：DEFFEND 把整军拉去离基地 5–7 格的外部驻点，等于走出四个 Pill Box 的掩护；
  每 600 帧换点又让行军反复。对空优先则把整组拖去追一架会飞的 Kirov。
- 已按 #275 回退（`AIR_FIRST`/`_defend_cell` 全部删除，教师测试通过），doctrine 三件套保留。

### 第二十一轮：doctrine2 —— 先确认 doctrine1 的 env1 存活不是单局噪声（预注册 #278–281，2026-10-24 17:15）

回退后代码 = doctrine1 的原样（时间片 / 聚焦 / 比例扩编）。这批不加新规则，只做复现。

| 臂 | 图 | 配置 | 步数 |
|---|---|---|---|
| env1 | arctic_circle | doctrine | 4000 |
| env3 | arctic_circle | doctrine | 4000 |
| env2 | dry_heat | doctrine | 4000 |
| env5 | dry_heat | doctrine | 4000 |

- **#278 复现性（主判据）**：两个 arctic 臂都活到 ≥3000 步，且 step 3000 时 `enemy_bld ≤ 30`
  （doctrine1 env1：2950 步 enemy_bld=21）。
- **#279 dry_heat 基线**：只记录两臂的败亡步与 army 峰值，与 doctrine1（1460）、
  defense1（1163 / 1962）并成分布，不下结论。
- **#280 反判据**：任一 arctic 臂 2500 前败、且 2000 步后 `enemy_bld > 35`
  ⇒ doctrine1 的 env1 存活是单局噪声，交战方向必须按 ≥3 局均值重判，不能凭一局定论。
- **#281 噪声**：每格 n=1；本批唯一用途是把 arctic 的样本从 1 增到 3（含 doctrine1）。

### 防空方向核实（2026-10-24 17:10，用户指出后重查）

用户的原话是准确的，本地 rulesmd 与公开资料都能对上：

- **基洛夫飞艇 `[ZEP]`**：苏军；`Prerequisite=NAWEAP,NATECH`（战车工厂 + 作战实验室）；
  `Cost=2000`、`Strength=2000`、`Armor=medium`、`Speed=5`（很慢）、`Primary=BlimpBomb`
  （250 伤害、射程 1.5、BlimpHE 成片杀伤）——[data/rulesmd.ini:11212](../../ai/data/rulesmd.ini#L11212)。
- 出场语音 "Kirov reporting" 与"先拆防空再放基洛夫"的用法可查
  [C&C Wiki: Kirov Airship](https://cnc-central.fandom.com/wiki/Kirov_Airship_(Red_Alert_2))、
  [TVTropes: Soviet Units](https://tvtropes.org/pmwiki/pmwiki.php/Characters/CommandAndConquerRedAlertSeriesSovietUnits)。
- **盟军防空三件套（本地 rulesmd）**：
  - 爱国者导弹 `[NASAM]`：1000 元、900 血、`Power=-50`、`TechLevel=4`、
    `Prerequisite=BARRACKS,GACNST`，`RedEye2` 75 伤害 / 射程 **12**（[data/rulesmd.ini:12076](../../ai/data/rulesmd.ini#L12076)）。
  - IFV `[FV]`：600 元、`Primary=HoverMissile`（25 伤害 / 射程 6 / AAHeatSeeker2），
    `Prerequisite=GAWEAP`（[data/rulesmd.ini](../../ai/data/rulesmd.ini)）。
  - 守护者 GI `[GGI]`：400 元、`Secondary=MissileLauncher`（40 伤害 / 射程 8 / AAHeatSeeker2），`Prerequisite=GAPILE`。
- **引擎自带 AI 的同一套做法**：`AARatio=.14`、`AALimit=10`、
  `AlliedBaseDefenses=GAPILL,ATESLA,NASAM`、`BuildAA=NASAM,NAFLAK,YAGGUN`
  （[data/rulesmd.ini:3074,3084,3121](../../ai/data/rulesmd.ini#L3084)）——盟军 AI 的基地防御本来就
  把爱国者和 Pill Box 混编，数量上限 10。
- 一处需要以本地为准的出入：wiki 说简单 AI 不派基洛夫，但本地 `--ai-difficulty 0` 的日志里
  doctrine1 env5 在 step 1200 就有 `foe=kirov_airship:3`。按 AGENTS §4，训练数据以本地日志为准。

结论：**防空是产能方向，不是目标选择方向**。上一轮把地面军团的 ATTACK 目标改成先打飞机，
等于让整军去追一架会飞的单位，已证明有害；正确做法是建"防空层"——静态爱国者 + 机动防空车/守护者 GI，
地面军团保持原来的目标逻辑。

### 第二十二轮：防空层（预注册 #282–288，2026-10-24 17:30）

改动（一批，方向级）：
1. **静态防空**：`_defense_item` 在 2 座 Pill Box 之后开始插爱国者；平时目标 2 座，
   见到敌机后目标 4 座（rulesmd 自带 AI 是 14% 基地、上限 10）。
2. **机动防空**：见到敌机后开始买 IFV（600/25 伤害/射程 6）与守护者 GI（400/40/射程 8），
   目标各 2 个，用 `_air_seen` 一旦为真整局保持（基洛夫是流水生产，不是一次性）。
3. **不做目标重定向**：地面军团的攻击目标逻辑不动（defense1 已证明追飞机有害）。

| 臂 | 图 | 配置 | 步数 |
|---|---|---|---|
| env1 | arctic_circle | doctrine + 防空层 | 4000 |
| env3 | arctic_circle | doctrine（无防空层，对照） | 4000 |
| env2 | dry_heat | doctrine + 防空层 | 4000 |
| env5 | dry_heat | doctrine + 防空层 | 4000 |

- **#282 静态防空落地**：env2/env5 在 step ≤1500 的 `DAGGER_PROD bld=[...]` 里出现 ≥2 座
  `Allied Patriot Missile`；`air_seen` 后 ≤500 步出现 ≥3 座。
- **#283 基洛夫被击落**：`DAGGER_DEF` 的 `foe=kirov_airship:N` 在首次出现后 300 步内下降或消失。
- **#284 空袭损失**：env2/env5 的 `army` 从峰值到 step1600 的跌幅 ≤ 50%（defense1 是 100%，即全灭）。
- **#285 arctic 不退化**：env1 ≥3000 步且 step3000 `enemy_bld ≤ 30`（doctrine1 为 21）。
- **#286 反判据**：防空建了但 `kirov_airship` 计数不减 ⇒ 火力/位置不足，下一步改成
  "4 座 + 4 台防空车"的纯数量解，不再加新规则类型。
- **#287 结局**：任一臂胜 ⇒ 该配方进入重采；全 0 胜只否定"防空是唯一缺口"。
- **#288 噪声**：每格 n=1，只看 #282–#285 的机械读数。

### 第二十一轮读数：doctrine 存活不可复现（2026-10-24 17:16）

17:08:17–17:16:40（8.5 分钟），同代码同参数，只换随机种子。

| 臂 | 图 | 结局 | army 峰值 |
|---|---|---|---|
| env1 | arctic | **1569 步败**（doctrine1 同配置活满 4000） | 25 |
| env3 | arctic | 2090 步败 | 24 |
| env2 | dry_heat | 2089 步败 | 15 |
| env5 | dry_heat | 731 步败 | 15 |

- **#278 未达**，**#280 触发**：doctrine1 的 env1 存活是单局运气。
- 同配置四局步数 731–2090，doc1 那次 4000+ —— 结局步的方差 > 任何单一规则的效果，
  以后只认"机械读数（建筑/兵种/击杀）"，不再用存活步数论证方向。

（防空方向的核实与本轮预注册见上一节，改动已落在代码里。）

### 第二十二轮读数：防空层机械落地，但军队仍然没有规模（2026-10-24 17:31–17:40）

| 臂 | 图 | 防空 | 结局 | army 峰值 | 爱国者最多 | 建筑（我/敌） |
|---|---|---|---|---|---|---|
| env1 | arctic | 开 | 2027 步败 | 18 | 4 | 31 / 37 |
| env2 | dry_heat | 开 | 2374 步败 | 15 | 4 | 3 / 40 |
| env5 | dry_heat | 开 | 950 步败 | 15 | 3 | 4 / 26 |
| env3 | arctic | 关 | 2591 步败 | 31 | 0 | 30 / 47 |

- **#282 达成**：env1/env2 在 step ≤1500 建出 4 座 `Allied Patriot Missile`，对照 0 座。
  防空层从"规则永远选不到"变成可选中。
- **#283 无法判定**：`kirov_airship` 只在对照臂 step 2100 才被采样到 3 架；两个防空臂
  在 2027/2374 就结束，从未与基洛夫照面。#286 因此未触发。
- **#284 未达**：防空臂 army 峰值 15/18 < 对照 31 —— 每座爱国者 1000 信用点，
  4 座就是 4000，全部从军队预算里出。
- **#285 未达**：env1 只活 2027 步（要求 ≥3000），死时敌建筑 31（要求 ≤30）。
- **#287**：4 臂 0 胜。

**这一轮真正量出来的东西**（env2，`aa_env2.out.log`）：

- `pocket_min` 从 step 450 起**一直是 0**；PRESS 记录里 money 最低 6155、中位 12957 ——
  钱一到就花光，不是没钱，是没有留下。
- 362 次 PRESS 全部 `ok=True cmds=1`，但 `army` 从 step 250 到 2100 一直在 2–9 之间，
  峰值 15；同期敌对象 28→85、建筑 8→39。
- 兵种结构：车辆类按压 321 次、步兵类 41 次 —— **兵营生产线基本空转**。
- step 1500 的 `bld=[...]`：4 Pill Box、4 Patriot、2 Power Plant、2 Refinery、
  1 War Factory、1 Service Depot、1 Con Yard、1 Barracks、1 Airforce HQ —— **无 Battle Lab**。
- step 125 用全部 14 个开局单位对 26 格外 1 个征召兵发起 attack-field，step 250 `army=0`，
  之后 800 步没有可战之兵。

结论：防空层本身是机械正确的，但"军队没建"不是因为缺一条防空规则，而是
**两条生产线只有一条在出活，且唯一的开局军队在第 125 步就被送掉了**。

### 第二十三轮：生产双线 + 反应式防空 + 开局保军（预注册 #289–295，2026-10-24 17:45）

改动（一批，方向级）：

1. **采购双线**（`_queue_idle` + `PREFER_IDLE_QUEUE`）：每次购买先看哪个生产线队列是空的，
   空的先喂；都空/都忙才按伤害排序。aa1 的 321:41 车辆/步兵比就是"单通道喂两条线"的直接后果。
2. **反应式防空**：`RA2_AA_TARGET` 默认 0，`_air_seen` 之后 4 座。空军出现前不花这 4000 信用点。
3. **开局保军**（`_local_band`）：兵力没过 `ATTACK_VALUE` 时，局部交战圈从 30 格收回到
   16 格防御圈（静态炮火覆盖范围）；过了价值门或已承诺推进才用 30 格。

| 臂 | 图 | 双线 | 步数 |
|---|---|---|---|
| env1 | arctic_circle | 开 | 4000 |
| env3 | arctic_circle | 关（对照） | 4000 |
| env2 | dry_heat | 开 | 4000 |
| env5 | dry_heat | 关（对照） | 4000 |

四臂统一：反应式防空（AA_TARGET=0/AIR=4）、开局保军。唯一差别是 `RA2_QUEUE_PARALLEL`。

- **#289 步兵线运转**：双线臂 `own=` 里同时站着的 `guardian_gi` 峰值 ≥ 8（aa1 峰值约 5）。
- **#290 军队规模**：双线臂 army 峰值 ≥ 30（aa1 双线组 15/18，对照 31）；
  同一张图上双线臂 > 对照臂。
- **#291 开局不丢军**：双线臂 step 300 的 `army` ≥ 8（aa1 env2 = 1）。
- **#292 防空不乱花**：四臂 step ≤1500 的 `bld=` 里 Patriot = 0；`_air_seen` 之后才允许出现。
- **#293 对照不退化**：对照臂 army 峰值不比 aa1 更低（arctic ≥ 31，dry_heat ≥ 15）。
- **#294 结局**：任一臂胜 ⇒ 该配方进入重采；全 0 胜但 #289/#290 达成 ⇒ 继续沿此方向，
  全 0 胜且 #290 未达 ⇒ 方向否定，不再在采购/交战圈上修补。
- **#295 噪声**：每格 n=1，只认 `own=` / `bld=` 的机械读数，不用存活步数论证。

### 第二十三轮读数（parallel1，2026-10-24 17:40:59–17:50:25，4×4000 步）

| 臂 | 图 | 双线 | 结局 | army 峰值 | army@300 | 卫士峰值 | 爱国者@1500 | 实验室首现 | 钱袋@450+ |
|---|---|---|---|---|---|---|---|---|---|
| env1 | arctic_circle | 开 | 2138 步败 | 22 | 16 | 5 | 4 | 650 | 2800 |
| env3 | arctic_circle | 关 | 2388 步败 | 57 | 16 | 20 | 4 | 1000 | 0 |
| env2 | dry_heat | 开 | 2250 步败 | 40 | 15 | 7 | 4 | 650 | 0 |
| env5 | dry_heat | 关 | 1655 步败 | 24 | 16 | 5 | 4 | 650 | 1400 |

- **#289 未达**：双线臂卫士峰值 5/7，对照臂 20/5。旧的兜底本来就会在车辆线忙时喂兵营，
  队列偏好没有带来额外步兵。假设不被本批支持。
- **#290 混合**：env2 双线 40 > 对照 24，但 env1 双线 22 < 对照 57。军队规模仍由结局前的
  损耗决定，不是采购通道决定的。
- **#291 达成**：四臂 step 300 军队 15/15/16/16，aa1 env2 是 1。开局保军机械有效。
- **#292 无法判定**：四臂在 1500 步前全部出现 4 座爱国者 —— `_air_seen` 在每个种子里
  都提前锁存，预注册的"空军出现前 0 座"写死了不可满足的条件，如实记录。
- **#293 对照不退化**：arctic 57 ≥ 31，dry_heat 24 ≥ 15。
- **#294/#295**：4 臂 0 胜；每格 n=1，只读机械量。

**这一轮量出的新败因**（env3，`par_env3.out.log`）：

- step 1450 `army=35`、敌空军 2 架；step 1750 `army=18`、空军 3 架；step 2050 `army=0`。
  同一时段爱国者 4 座全在，`bld=` 里也一直有它们 —— 但军队在 `army_near=1` 处被打光。
  env2 在 1300–1750 步同样面 3 架基洛夫，军队 34→27，没被抹掉。
- 电力账（step 1500 建筑清单 × rulesmd）：env3 = 3 电厂 +600 vs 3 精炼 -150、
  2 车厂 -50、2 空军指挥部 -100、实验室 -100、4 爱国者 -200、兵营 -10、维修厂 -25
  = **-35**；env2 同刻 **+65**。停电把防空打成摆设，这是 env3 与 env2 唯一的结构差别。
- 结论：防空层不是没建，是建在停电的基地里；且军队不在防空伞下交战。

### 第二十四轮：电力经济 + 防空伞下交战（预注册 #296–302，2026-10-24）

改动（方向级，两处，都不新增采购类型）：

1. **电力规则**（`_power_balance` / `_power_item` / `POWER_RESERVE=50`）：站在 `build-defense`
   之上——防空/科技/扩编都在加负载（防空层 -200、科技链 -150），先保证净电力 ≥ 50。
   结构行按 rulesmd `Power=` 求和，名字不在表里的按 0 计（相当于 rulesmd 给建筑写 -0）。
2. **防空伞**（`_local_band(..., air=)`）：一旦 `_air_seen`，局部交战圈无论价值门是否通过
   都锁在 16 格（静态炮火覆盖圈），军队不再跑到伞外和空军对射。

| 臂 | 图 | AI | 电力规则 |
|---|---|---|---|
| env1 | arctic_circle | 0 | 开（RESERVE=50） |
| env3 | arctic_circle | 0 | 关（RESERVE=-99999，对照） |
| env2 | dry_heat | 0 | 开 |
| env5 | dry_heat | 0 | 关（对照） |

四臂统一（与 parallel1 同底）：难度 0、双线、反应式防空、开局保军、防空伞。
唯一差别是 `RA2_POWER_RESERVE`。`DAGGER_PROD` 新增 `pwr=` 列，直接读净电力。

- **#296 电力不掉负**：处理臂从第一个 `pwr=` 样本起到终局，`pwr >= 0` 的样本 ≥ 90%；
  对照臂允许出现负值。
- **#297 停电不再杀防空**：处理臂若出现 `pwr < 0`，其后的 `bld=` 里爱国者数量不得下降
  （停电状态下不作为是失败信号，不是目标）。
- **#298 基洛夫可被击落**：看到 `kirov_airship` 的处理臂，在 300 决策内该计数归零或
  军队规模不低于首次看到时的 80%；对照臂若同样做到，则本条不构成差别。
- **#299 伞下交战**：空军在场时，`DAGGER_DEF` 的 `army_near` 与 `d_enemy_min` 之差不出现
  "军队 0 / 敌机在 8 格内"持续 ≥ 100 决策。
- **#300 军队不因防空被掏空**：处理臂 army 峰值 ≥ 25（parallel1 双线臂 22/40）。
- **#301 结局**：任一臂胜 ⇒ 配方进入重采；全 0 胜但 #296/#298 达成 ⇒ 沿方向继续；
  全 0 胜且 #296 未达 ⇒ 电力假设否定。
- **#302 噪声**：每格 n=1，只认 `pwr=` / `bld=` / `army` 的机械读数；不拿存活步数论证因果。

### 第二十四轮读数（power1，2026-10-24）

四臂全部终局，**4/4 败**；没有任何一臂出现基洛夫（`foe=` 里 kirov 计数全程 0），
所以 #298 本轮**无法判定**，不能记成"通过"。

| 臂 | 图 | 电力规则 | 终局 | pwr_min | pwr≥0 占比 | 爱国者峰值 | 停电时爱国者 | army 峰 | 敌峰 | 建筑峰 |
|---|---|---|---|---|---|---|---|---|---|---|
| env1 | arctic | 开（50） | loss@1708 | -35 | 97.1%（35 样本） | 1 | 0 | 35 | 50 | 15 |
| env3 | arctic | 关（对照） | loss@1662 | -100 | 91.2%（34） | 0 | 0 | 47 | 61 | 12 |
| env2 | dry | 开（50） | loss@3366 | +15 | 100%（68） | 4 | 0 | 34 | 71 | 22 |
| env5 | dry | 关（对照） | loss@2072 | -100 | 95.2%（42） | 4 | 0 | 23 | 58 | 20 |

逐条：

- **#296 电力不掉负：达成。** 处理臂 97.1% / 100% ≥ 90%；对照臂各出现 2–3 个负样本，
  最低 -100。env1 在 step 500 有唯一一个 -35 样本（35 个样本里 1 个）。
- **#297 停电不再杀防空：达成（机械读数）。** 四臂都**没有**"pwr<0 时还有爱国者站着"的样本
  （parallel1 env3 是 4 座爱国者站在 -35 里一发不响）。env2 全程 +15 以上。
- **#298 基洛夫：本轮无样本，未判定。**
- **#299 伞下交战：达成（空条件）。** `army_near==0 且 d_enemy_min≤8` 的最长连续段
  只有 1 个采样（50 决策），没有 ≥100 决策的空窗。
- **#300 army 峰 ≥25：处理臂达成**（35 / 34）。对照 env5 只有 23。
- **#301 结局：0 胜，但 #296 达成 ⇒ 按预注册沿方向继续，不否定电力假设。**
- **#302 噪声：每格 n=1。** env2 活到 3366 而 env5 只到 2072，只能记为"机械观察"，
  不作为因果。

**这一轮读出的真问题**（比电力更硬）：

1. **杀我们的是地面集团，不是基洛夫。** env2 终局 `foe=conscript:11,war_miner:6,shock_trooper:6,apocalypse:4`、
   `enemy=70`、`enemy_bld=33`；我们 `army=34`、`bld=22`。env1 终局 `enemy=50` 对 `army=35`。
   四臂的军队峰值（35/47/34/23）全部低于敌方峰值（50/61/71/58）——产能差距没有缩小。
2. **科技线是绕远的。** rulesmd `[ATESLA] Prerequisite=POWER,RADAR,GACNST`、`TechLevel=6`：
   光棱塔只需要**空指部（RADAR）+ 电厂 + 建造场**，**不需要战斗实验室**。
   教师现在先造 2000 块的实验室再买光棱，等于把唯一能打到敌方建筑群的兵种推迟一整条链，
   并锁死 2000 现金。
3. **防御选择仍按"最便宜"。** `_defense_item` 不看 rulesmd 自带的
   `AntiInfantryValue/AntiArmorValue/AntiAirValue`（地堡 25/10/0、爱国者 0/0/25、
   光棱/磁暴 25/25/0），也不看敌方兵种构成；防空/反步兵/反装甲是同一个按钮。
4. **射程仍没进决策。** 覆盖圈还是 16 格常数；6 种防御的真实射程是 5.5 / 8 / 12
   （见 `docs/defense-mechanics-2026-10-24.md`）。

### 第二十五轮：把防御表接进决策（预注册 #303–309，2026-10-24）

改动（四处，全部只读 rulesmd 已有字段，不新增作弊信息）：

1. **提取器补字段**：`extract_rules.py` 输出 `aa` / `ag`（由弹药 `AA=`/`AG=` 解析）、
   `secondary`、`guard_range`、`anti_infantry/anti_armor/anti_air`，并重新生成
   `tensor_rules.full.json`。
2. **防空改数据判定**：`_is_aa_type` 先读表字段 `aa`；表缺行时才回退旧的 `AA_NAMES`。
3. **覆盖圈按真实射程**：新增 `_cover_ring(adapter, air)`，由每座已建成武装建筑的
   `range` 算出覆盖半径；`_local_band` 的 16 格常数换成"最远覆盖 + 4 格缓冲区"，
   且对空/对地分开（爱国者 12 只覆盖空中目标，地堡 5.5 只覆盖地面）。
4. **防御按 AI 权重选型**：`_defense_item` 用敌方构成 × `anti_*` 权重选型；
   空气多 → 爱国者，步兵多 → 地堡，装甲多且 RADAR 在 → 光棱塔。
5. **科技线截短**：光棱塔的前置改判为 `RADAR`（空指部），不再要求 `GATECH`；
   实验室只在需要更高级单位时才建。

| 臂 | 图 | 配方 |
|---|---|---|
| env1 | arctic_circle | 全开（表驱动防御） |
| env3 | arctic_circle | 对照：旧 16 格 + 名字防空 |
| env2 | dry_heat | 全开 |
| env5 | dry_heat | 对照：旧 16 格 + 名字防空 |

- **#303 表字段落地**：`tensor_rules.full.json` 里 6 种防御 `aa`/`ag` 与 rulesmd 一致
  （地堡 B、爱国者 A、光棱 B、哨戒 B、高炮 A、磁暴 B），单测覆盖。
- **#304 防空判定去名字化**：名字不在旧 `AA_NAMES` 表里的高炮（`Soviet Flak Cannon`）
  经表字段判为对空，地堡/GI 判为非对空。表按类型名索引，故"改名别名"不可测；
  表缺行时仍回退名字表（只证明表路径优先）。
- **#305 覆盖圈正确**：单测里一座爱国者（12 格）只把空中目标算进覆盖，
  一座地堡（5.5 格）只算地面；`_local_band(air=True)` 等于最远对空覆盖 + 4。
- **#306 防御选型**：敌空军在场时 `_defense_item` 返回爱国者；敌装甲为主且 RADAR 在时
  返回光棱塔；敌步兵为主时返回地堡。三类各一条断言。
- **#307 科技线**：光棱塔的合法性只由引擎掩码给（`POWER,RADAR,GACNST`，RADAR 即空指部），
  `_defense_item` 不需要实验室；单测在没有任何 Battle Lab 条目时仍返回光棱塔。
  `_tech_item` 的 `GATECH` 只保留给光棱坦克（`[SREF] Prerequisite=GAWEAP,GATECH`）。
- **#308 真局机械读数**：处理臂在首次遇到敌装甲/空军之后 600 决策内，
  `bld=` 里出现对应的防御类型；对照臂无此要求。
- **#309 结局与噪声**：全 0 胜但 #303–#307 达成 ⇒ 沿方向继续；每格 n=1，
  只读机械量，不拿存活步数论证因果。

### 第二十五轮读数（def25，2026-10-24 18:12–18:27，4×4000 步）

读数脚本 `runs/_def25_read.py`（结果存 `runs/def25_summary.txt`）：

| 臂 | 表驱动 | 结局 | 结束步 | 峰值军队 | 电力最低 | 爱国者首步 | 首次敌空军 | 光棱塔 |
|---|---|---|---|---|---|---|---|---|
| env1 | 开 | 负 | 3566 | 49 | −60 | 700 | 3250 | 从未 |
| env3 | 关 | 负 | 2060 | 53 | −50 | 700 | 1450 | 从未 |
| env2 | 开 | 负 | 1875 | 52 | **−425** | 900 | 1100 | 从未 |
| env5 | 关 | 负 | 2087 | 50 | −50 | 950 | 1400 | 从未 |

1. **#303–#307 全部达成，但 #308 FAIL，且 FAIL 的方向指向一个 latch bug。**
   四臂的爱国者都比"首次见到敌空军"早 200–2550 步出现（d = −2550 / −750 / −200 / −450）。
   调试探针抓到触发源：`AIR_LATCH name=Soviet Spy Plane slot=119` —— 苏联侦察机的
   6 伤害机炮让 `_air_seen` 永久锁死，之后每一个防御决策都走防空分支，
   `DEFENSE_TARGET=4` 全被 4 座爱国者吃掉，地堡只买到 1–2 座，光棱塔一次没出。
2. **不是科技线的问题。** 四臂都建出了空指部与作战实验室（`Allied Airforce Command
   Headquarters`、`Allied Battle Lab` 均在 `bld=` 里出现过），#307 的截短生效了；
   光棱塔没出现纯粹是因为 latch 让防御选型永远停在防空分支。
3. **电力是第二个独立缺陷，不是解释。** env2 电力最低 −425（38 个采样里 5 次负值），
   全线欠电会冻结车厂/防御建造；env1 −60、env3/env5 −50 只是轻微。
   但 env1 电力只差 60 也照样 0 胜，所以电力只记作下一轮的控制变量，不作为败因。
4. **结局是 4/4 负，但 #309 写明"全 0 胜但机械项达成即沿方向继续"**；本轮机械项
   的失败是机械性的（latch），修法与判据如下，不推翻表驱动方向。

### 第二十五轮 25.1：侦察机不锁存 + 防空/地面预算分离（预注册 #310–#313，2026-10-24）

改动（两处，均在 `commander_teacher.py`）：

1. `_air_threat(item)`：只有"真能对地攻击"的飞行器才算空中威胁
   （`damage >= AIR_THREAT_DAMAGE = 20`）。基洛夫 250、火箭飞行兵 25、大黄蜂 40、
   MIG 750 通过；侦察机 6、运输机 0 不通过。`_air_seen` 的 latch 只认这批。
2. `_ground_defense_count(adapter)`：只数非防空防御；`_defense_item` 用
   `ground >= 2` 决定"还要不要地面炮"，与 `AA_TARGET_AIR=4` 的防空预算相互独立。

| 臂 | 图 | 配方 |
|---|---|---|
| env1 | arctic_circle | 表驱动 + 25.1 修复 |
| env3 | arctic_circle | 25.1 修复 + `RA2_DEF_TABLE=0`（旧 16 格/名字防空） |
| env2 | dry_heat | 表驱动 + 25.1 修复 |
| env5 | dry_heat | 25.1 修复 + `RA2_DEF_TABLE=0` |

判据（跑完按 `runs/_def25_read.py` 的字段核）：

- **#310 侦察机不再锁存**：四臂的 `patriot_first` 必须 ≥ 本轮同臂的首次敌空军步，
  或该臂根本不建爱国者（`never`）。出现"爱国者早于任何 ≥20 伤害飞行器"即 FAIL。
- **#311 地面预算独立**：在爱国者已达 4 座的前提下，`_ground_defense_count` 仍能到 2；
  真局读数要求 env1/env2 任一步 `bld=` 里同时有 4 座爱国者**和** ≥2 座地面防御，
  或出现 `Allied Prism Cannon`。单测 `standing_aa=4` 已绿。
- **#312 光棱塔可被选中**：四臂都建过空指部时，只要敌方单位里装甲占比最高，
  `_defense_item` 就应返回光棱塔；真局读数以"光棱塔首次步"记录，不出现记 FAIL 并转查
  敌方构成统计口径（该项是观察项，不阻断 #313）。
- **#313 结局与回退**：仍按 #309，0 胜不否定方向；但若 #310/#311 达成而某臂结束步
  比本轮同臂少 30% 以上，视为回退，先查电力（env2 的 −425）。
- 本轮仍 n=1/格，只读机械量与回退，不拿单局存活论证因果。


### 第二十六轮前置任务 3：bc6 规则卡片 A/B（预注册 O1–O5，2026-10-24）

变量只有一个：规则卡片 29 → 45 列。新增 16 列全部来自 `env/tensor_rules.full.json`
（第二武器槽 `secondary_*`、`aa_any`/`ag_any`、`anti_*` 权重、`guard_range`、
`max_occupants`、`can_be_occupied`、`is_base_defense`、`conditional_weapons`、
`weapon_count`），列序见 `runs/_rules_obs_build.py::SCALARS`，卡片由
`--idname runs/_idname_full.json --idname runs/_idname_recovered.json` 重建
（known 行 549，与旧卡一致；`env/test_rule_card.py` 5 组全绿）。

- **语料**：`runs/commander_bc5.npz` 原样；split 仍为按局分组、seed 7。
- **臂 A（无卡控制）**：复用既有 `runs/bc5_prior_s{0,1,2}.pt`——同语料、同配方
  （8 epoch / batch 8 / lr 3e-4 / `--no-balance`）、同种子、同 split；训练器与无卡
  架构本轮未改（`env/test_rule_card.py` group3 断言无卡同构）。若开跑时语料哈希或
  split 与 2026-10-23 不一致，则整套臂 A 重跑，不拿旧 checkpoint 凑数。
- **臂 B（45 列卡）**：`runs/bc6_card_s{0,1,2}.pt`，配方与臂 A 完全相同，唯一差异
  `--rule-card runs/type_features.npz`。
- **判据**（阈值不许看结果后改）：
  - **O1** 无单类塌陷：每个标签里出现过的 mode，`|预测占比 − 标签占比| ≤ 0.15`。
  - **O2** NOOP 学得会：预测 NOOP 占比 ≥ 0.5 × 标签 NOOP 占比。
  - **O3** 不是背题：held-out `top1_mode` ≥ in-corpus `top1_mode` − 0.10。
  - **O4** PRODUCE 不再被饿死：预测 PRODUCE 占比 ≥ 0.5 × 标签 PRODUCE 占比。
  - **O5（本轮新增）** 卡片不吃掉准确性：卡片臂 3 种子 in-corpus `top1_item_id`
    均值 ≥ 无卡臂均值 − 0.02。
- **授权规则**：O1–O5 全过才允许带卡先验进 PPO；任一不过就报数字并停下，
  卡片留在仓库但不进训练。**O1–O4 两臂都判**，O5 是臂间比较。
- **时间/范围**：3 个卡片种子 × ~12 分钟（bc5 实测 09:31→09:43→09:55）≈ 36 分钟，
  加两臂 6 模型评估 ~6 分钟；不采新数据、不跑真局。

开跑前锁定的哈希（不一致则整套重跑）：

- `runs/commander_bc5.npz` sha256 前缀 `5444e9e746cbeba4`
- `runs/bc5_prior_s0.pt` sha256 前缀 `2ae7060ad1732b9d`

执行脚本：`runs/_train_bc6_card.sh`（只训 3 个卡片种子 + 复用 3 个无卡对照 + 两臂评估），
读数：`runs/_bc6_read.py runs/bc6_card_eval.log`。

### 第二十六轮：光棱串联 + 光棱预算 + 大兵部署姿态（预注册 #314–#318，2026-10-24）

三处改动，全部由 `commander_teacher.py` / `env/actions.py` 的开关控制，
同一份代码靠环境变量分臂；单测已绿（`COMMANDER_TEACHER_OK`、`GEOMETRY_OK`、
`TEST_RULE_CARD_OK groups=5`、`RULES_EXTRACT_OK`）。

1. **光棱预算**：`_defense_item` 在"非防空地面防御 ≥ 4"后不再返回，除非
   `_prism_count < RA2_PRISM_TARGET`（默认 3）；且 4 座后跳过非光棱条目。
   对应 round25 的实测：即使科技线立着，四臂也从未买过光棱塔。
2. **光棱串联**：`env/actions.py::_prism_spot_order` 把待放格按"距最近光棱塔
   2~8 格"优先排序（`[PrismSupport] Range=8`，rulesmd.ini:23847）；
   `RA2_PRISM_GEO=0` 走旧的近/远 argsort。
3. **大兵部署姿态**（用户批准）：`RA2_DEPLOY_POSTURE=1` 时，若
   `base_threat` 非空、无 `may_attack`/`committed`、`deploy_settled`，且站立的
   可部署步兵 ≥ 2（永远留 1 个能走路的人），教师发 `deploy-posture`；`hold`
   期间不 ATTACK/DEFEND/起身；`down` 连续 200 决策后强制起身。
   控制臂 `RA2_DEPLOY_POSTURE=0` 保持 25.1 行为。

**臂**（`RUN=r26a` / `r26b`，各 4000 步，`CAP=10`、`FAC=2`，难度 0）：

| 波 | 实例 | 图 | geo | posture |
|---|---|---|---|---|
| A | env1 | arctic_circle | 1 | 1 |
| A | env3 | arctic_circle | 0 | 0 |
| A | env2 | dry_heat | 1 | 1 |
| A | env5 | dry_heat | 0 | 0 |
| B | env1 | arctic_circle | 1 | 0 |
| B | env2 | dry_heat | 1 | 0 |

`geo=0` 同时把 `RA2_PRISM_TARGET=0`（复现 25.1 的"四座即止"）。
读数：`runs/_def25_read.py r26a|r26b`（已扩 `down_peak/down_first/down_near/
down_run/nofoe_run/prism_chain_min/prism_samples`）。

**判据**（阈值不许看结果后改）：

- **#314 光棱预算生效**：A 波 geo=1 臂（env1/env2）`prism_first` 不为 `-`。
  若整局 `bld=` 的非防空地面防御峰值 < 4，记 UNREACHED（不算 PASS，转查防线铺设）；
  对照组 env3/env5 的 `prism_first` 必须为 `-`。
- **#315 串联落位**：A 波至少一个 geo=1 臂 `prism_samples > 0` 且
  `prism_chain_min ≤ 8.5`（8 格支撑 + 0.5 格坐标取整）；geo=0 臂
  `prism_samples == 0`。max 距离只记录，不作 FAIL。
- **#316 部署姿态**：A 波任一臂 `down_peak ≥ 2`（姿态确实发得出去）；
  A 波所有臂 `nofoe_run ≤ 2` 个采样（≈24 决策；不允许 2026-10-22 那种
  "无敌扎堆几百步"）；B 波 `down_peak == 0`。A 波全臂 < 2 记 FAIL，先查
  `base_threat`/掩码/`deploy_settled`。
- **#317 回退门**：每臂 `peak_army ≥ 0.7 × 25.1 同实例峰值`
  （env1 49 / env3 53 / env2 52 / env5 50），或该臂获胜；否则视为回退，
  先查 `down_*`/`pwr_min` 再谈方向。
- **#318 结局**：同 #309，0 胜不否定方向；逐臂记录 verdict/end。

**时间/范围**：A 波 4 臂并行 ~15–20 分钟，B 波 2 臂 ~15 分钟；不采新数据。
`bc6`（任务 3）未出 O1–O5 结论前，本轮不上卡片；真局全部跑纯规则教师。

### 26-A 波读数与两个已证伪的实现缺陷（2026-10-24）

A 波（`r26a`）四臂全负：env1 end=1729 peak 35（首次开局 limbo 自锁，重启后重跑）、
env3 end=2801 peak 43、env2 end=2434 peak 35、env5 end=1601 peak 20。
面板峰值：Pill Box env1 4 / env3 4 / env2 5 / env5 4；Prism env1 1 / env2 1 /
env3 0 / env5 0。`prism_first` env1 700、env2 1050；`prism_samples` 全臂 0。

按日志定因，两条都是**实现缺陷，不是规则无效**：

1. **光棱串联放置崩**（`env/actions.py:67 _prism_spot_order`）。放置查询给的
   `spots` 是 `(N,1,3)` leptons、已站立塔是 `[(x,y),...]`，直接相减广播成
   `(173,1,3)` vs `(1,1,2)` 抛 `ValueError`。env1 的 `DAGGER_PLACE_ERR` 从
   step 684 连续到 1020（共 25 次），正好覆盖第二座起的全部放置窗口。
   第一座能落地是因为当时还没有己方塔、`prisms` 为空走早退分支 —— 也就是说
   **第二座光棱从来就不可能放下**，#315 的机制在波次 A 里根本不存在。
   修法：进入距离矩阵前把两边都压成 `(N,2)`；`env/_tactics_geometry_test.py`
   加了真实形状的回归（含 `(0,1,3)` 空表）。
2. **起身按排在建造/生产规则之后**。`combat_slot` 为假时建造规则先返回，趴下
   的兵永远轮不到起身（env1 `nofoe_run=4` 采样 = 离敌 48 步仍趴着，71 次
   DEPLOY 抖动）。已把 `stand-up-deployed`/`deploy-posture` 挪到
   `combat_slot` 块之前（`env/commander_teacher.py`，测试 `COMMANDER_TEACHER_OK`）。

因此：**波次 A 对 #315/#316 作废**（判据未变，测的是坏掉的机制）；
`r26a` 的 #314 字面通过（geo=1 臂 `prism_first` 非 `-`、对照臂为 `-`）保留记录。
用同一批臂、同一套 #314–#318 阈值重跑，记 `r26c`：修好的代码 + 未改任何阈值。

### 26-C 波（修好后的重跑，判据未改）

| 臂 | geo | posture | 结局 | end | peak_army | pill_first | prism_first | prism_samples | prism_chain_min | down_peak | nofoe_run | deploy_press | pwr_min(负采样) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| env1 | 1 | 1 | 实例废 | - | - | - | - | - | - | - | - | - | - |
| env2 | 1 | 1 | loss | 2046 | 42 | 150 | 600 | 27 | **2.0** | **12** | **1** | 126 | -275 (7/41) |
| env3 | 0 | 0 | loss | 2471 | 35 | 100 | 1450 | 0 | - | 0 | 0 | 0 | -50 (1/50) |
| env5 | 0 | 0 | loss | 2743 | 47 | 100 | - | 0 | - | 0 | 0 | 0 | -125 (2/55) |

判定（阈值与 26-A 完全一致，未松）：

- **#314 FAIL（对照被污染）**：A 侧 env2 `prism_first=600` 正常，但对照组 env3
  （`RA2_PRISM_TARGET=0`）仍买到 1 座（1450）。原因：`PRISM_TARGET=0` 的闸门在
  `ground >= DEFENSE_TARGET` 前不关，按权重选型时光棱对"重甲+步兵"混合的得分高于
  盒子，所以控制臂能偷到 1 座。要真对照，`PRISM_TARGET=0` 还须跳过 prism 条目。
- **#315 PASS**：env2 `prism_samples=27`、`prism_chain_min=2.0`（≤8.5）；两个 geo=0 臂
  `prism_samples=0`。三臂 `PLACE_ERR` 全为 0（放置崩溃已消）。
- **#316 PASS**：env2 `down_peak=12 ≥ 2`、`nofoe_run=1 ≤ 2`、`deploy_press=126`；
  posture=0 的 env3/env5 `down_peak=0`、`deploy_press=0`（即 B 波对照效果，未再单开 B 波）。
- **#317**：env2 42 ≥ 0.7×52=36.4 PASS；env5 47 ≥ 35 PASS；env3 35 < 0.7×53=37.1
  **FAIL**（-2.1，控制臂代码路径本轮未变，属单种子噪声量级）。
- **#318**：0 胜（3/3 负）。

**环境问题**：env1 现三连开局 limbo 自锁（`deploy_mcv: RuntimeError`、`conyard=False`、
`place_attempts={}`，失败日志 `runs/r26c_env1_fail2.log` / `_fail3.log`）。重启不再
自愈，需要单独修这个实例或换替身。

### 下一轮（#27）先修的攻击授权缺陷（26-C env2 直接读数）

env2 1625 步：`attack-visible-target` / `why=attack-building-cell-n32-dmin2-dmed10`
把 41 个单位的全军压到 (29,48) 的一栋建筑上，之后 1600→1950 军力 41→33→27→16→8，
敌人对象数 45→66，`atk_val/def_val` 从 14300/10800 变成 3300/21000。
授权门票 `_attack_allowed(army_value, enemy_MOBILE_value)` 只比较**敌方机动兵力**：
视野里的 32 座建筑、基地静态火力、以及 10 格内正在赶来的增援都不在分母里，
所以"1.5x 机动兵力"可以给一次必然亏本的攻城盖章。27 轮的第一件事是把**目标点周围
敌方静态防御（表里 `is_base_defense` + 射程）**计入门票，并在没有己方静止火力覆盖
进场路线时不批准建筑攻击；A/B 用同一个 env2/env5 对。

## 第二十七轮 A 波：防空教条（预注册 #319–#322，2026-10-24）

用户给的打法（原版数值已核）：爱国者 `[NASAM]` 是 **1000 块 / -50 电 / 只打空（AG=no）/
射程 12**，盟军没有核电（`[NANRCT]` 是苏军 +2000），所以静态防空的钱是电网不是银行；
常规防空走机动：`[FV]` HoverMissile 25×2 射程 6、守护者 GI `[MissileLauncher]` 40 射程 8，
两者 **0 耗电**。26-C env2 的 `AA_TARGET_AIR=4` 正好把电吸穿（700 步 15、1150 步 -60）。

改动（只在教师侧，不动卡片）：

1. `RA2_AA_TARGET_AIR` 默认 4 → **1**（保留一座静态防空，拿它的 12 格射程）。
2. `RA2_AA_MOBILE_TARGET` 默认 4 → **6**（`_first_aa_mobile` 按 `aa伤害/造价` 排序，
   GGI 0.1 高于 IFV 0.042，与"出 IFV 或重装大兵"一致）。
3. 新增 `RA2_AA_POWER_FLOOR`（默认 100）：静态防空条目在
   `_power_balance + 自身耗电 < floor` 时直接跳过，宁可留一个缺口也不让基地掉电。

**A 波臂**（除防空三旋钮外与 `r26c` 完全一致：geo=1、prism=3、姿态开）：

| 臂 | 图 | patriot 上限 | 机动防空 | 电闸 |
|---|---|---|---|---|
| env2 | dry_heat | 1 | 6 | +100 |
| env3 | arctic_circle | 1 | 6 | +100 |
| env5（对照） | dry_heat | 4 | 4 | 关（-10000） |

**判据**（开跑前定，不得看结果后改）：

- **#319 电不吃穿**：两个新臂 `pwr_min ≥ -50`，且新臂 `pwr_neg` 采样数 < env5 对照；
  env5 若也 ≥ -50，记 NOCONTRAST（说明本局空中威胁没到，不能判）。
- **#320 防空不减配**：新臂 `aa_mob_max ≥ 4` 至少一次采样；且 `table_defs` 里仍有
  Patriot（静态 1 座仍在）。任一不满足 = 防空被打穿，先修再谈。
- **#321 没拿军力换电**：新臂 `peak_army ≥ 0.9 ×` 同图对照 env5 的 `peak_army`。
- **#322 结局**：0 胜不否定教条；逐臂记录 verdict/end。真局教师自评，不采数据。

**时间/范围**：3 臂并行 ~15–20 分钟；`bc6` 的 O1–O5 结论出来前不动规则卡片。

### 第二十八轮：银行转兵力 + 单位表过滤 + 平局攻击门（预注册 #327–332，2026-10-24）

`r27b` 三臂读数（全 0 胜，但那不是本轮的判据）：

| 臂 | 图 | 结局 | 决定性读数 |
|---|---|---|---|
| env2 | dry_heat | 1883 步败，己方建筑 0 | 1650 步同时失去基地/车厂，银行仅 2.5K |
| env3 | arctic | 2988 步败 | 1400–1950 步 38 兵、atk_val 25.9K / def_val 19.9K（1.30×），**全局只按出 4 次 ATTACK**，enemy_bld_hp 5.2K→31.5K |
| env5 | dry_heat | 3727 步败 | `aamob=3` 里 2 个是 BlackHawk Transport |

因此本轮改三处，全部按表/按读数，不加减名字清单：

1. **A 防空按表过滤**：`_row_hits_air` 加伤害下限 10（狗的 VirtualScanner 0、工程师
   DefuseKit 1 不再算防空）；`_first_aa_mobile` 剔除飞行器与 `MovementZone=Water`
   条目；`_aa_mobile_count` 同规则。开关 `RA2_AA_FILTER`（默认 0 = r27 旧读法）。
2. **C 车厂目标随银行**：`RA2_FACTORY_DYNAMIC=1` 时，银行 ≥ `RA2_FACTORY_BANK`(6000)
   且车厂队列不空闲 ⇒ 目标抬到 `RA2_FACTORY_MAX`(4)；否则仍是 2。
3. **E 攻击门分层**：全局门 `RA2_ATTACK_FLOOR` 默认 1.0（平局即可出门），
   目标点 1.5× 口袋门不变。理由：1.5× 全局 × 1.5× 口袋 = 2.25×，对产能占优的
   Computer 永不成立（env3 实测 1.30× 卡 1500 步）。

**臂**（其余与 `r27b` 完全一致：miner 10、fac 2、prism geo/target 3、姿态、并行队列）：

| 臂 | 图 | AA_FILTER | FACTORY_DYNAMIC | ATTACK_FLOOR |
|---|---|---|---|---|
| env2 | dry_heat | 1 | 1 | 1.0 |
| env3 | arctic_circle | 1 | 1 | 1.0 |
| env5（对照） | dry_heat | 0 | 0 | 1.5 |

**判据**（开跑前定，不得看结果后改；每格 n=1，只看机械读数）：

- **#327 A 生效**：处理臂 `press=` 里不出现 BlackHawk / Aegis / Sea Scorpion /
  Amphibious Transport（大小写不敏感），且 `own=` 里无 `blackhawk_transport`。
  对照臂若也没买，记 NOCONTRAST（本局没给 AI 这条错路）。
- **#328 C 生效**：任一处理臂 `bld=` 里 `Allied War Factory` 计数 ≥2 至少一次；
  或（更弱）该臂在银行 ≥8K 的窗口内 300 步内银行腰斩。若两处理臂都只有 1 座车厂
  且银行没降 ⇒ 产能不是"加车厂"能解的，下一轮转 `ARMY_CAP`。
- **#329 A 不计假**：处理臂 `aamob` 在 step ≥1200 的采样中不为"飞行器/海军"贡献
  （与 #327 互证）。
- **#330 E 开门**：处理臂 ATTACK 按下次数 / 1000 决策 ≥ 3× 对照臂；且至少一个处理臂
  `enemy_bld_hp` 峰值之后下降过（末值 < 峰值）。只开不降 = 换了个方式送兵，记 FAIL。
- **#331 结局**：0 胜不否定上述三条；有胜则按该配方复跑 ≥3 局再谈。
- **#332 无回归**：三臂 `done=1 fail=0`，且无 `DAGGER_OPENING_LOST`。

**时间/范围**：3 臂并行，4000 步，预计 10–15 分钟。`env/` 在批中冻结。

### 规则卡片缺口（下一版 46 列，等 bc6 结论后动）

苏联三种高炮共用一张带溅射的弹头：`[FlakWH] CellSpread=1.0`（炮塔 `[FlakWeapon]`
射程 12）、`[FlakTWH] CellSpread=1.0`（履带）、`[FlakGuyWH] CellSpread=1.0`（防空兵），
即苏军防空是**面杀伤**，扎堆的步兵/飞行器会被一炮多杀。当前 45 列卡片没有
`cell_spread` 这一列，教师与学习器都看不见"面杀伤 vs 单体"。加列会改变卡片形状、
让正在跑的 bc6 A/B 作废，所以**本轮只记录、不动卡片**；bc6 出 O1–O5 后作为第 46 列
（含 `PercentAtMax`）一并重采重训。
