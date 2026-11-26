#!/usr/bin/env bash
# Card A/B at the FULL production budget, --repeats seeds per arm (#97 -> #88).
#
# Why this batch exists: the single-draw card A/B is already uninterpretable.
# The card-less control re-trained at the production recipe scored in-corpus
# top1_item_id 0.496 while the DEPLOYED P5 checkpoint -- same corpus, same
# recipe -- scores 0.623 on that same tier (runs/_fix2_eval.log, task-2-fix1
# report §5).  Run-to-run variance of one training draw is therefore larger than
# the +-0.06 deltas the gate judged, so no single run can settle #88.  Now that
# env/train_commander_bc_v2.py takes --seed, the arms below differ ONLY in
# --rule-card and each seed is recorded in its own checkpoint, so the gate has
# to be read on the MEAN +- SPREAD over repeats, never on one draw again.
#
# Recipe = P5's own command.  runs/p5_train.log's header records the parts it
# prints (BC_BALANCE none, BC_SCENARIO_DROPOUT 0.20, 20 BC_EPOCH lines, data =
# 4090 rows of bc3c, SAVED runs/commander_p5.pt) and the checkpoint payload
# restates data/balance/scenario_dropout; lr and batch are not in that log, and
# the two documents that name the command that produced it agree on
# `--no-balance --epochs 20 --batch-size 8 --lr 3e-4` (docs/route-2026.md "P5
# prior" paragraph and runs/_sdd/plan-2026-10-23-recorder-labels-diversity/
# progress.md Task 6 Step 1).  Overridable below via EPOCHS/BATCH/LR because
# runs/_fix2_arm{A,B}.pt used the trainer DEFAULTS (lr 1e-4) instead -- those
# arms are NOT comparable to these on lr, which is the other reason to re-measure.
#
# Nothing here launches the engine.  The instance guard is still called before
# every arm: this is GPU work, and an overlapping batch would corrupt both
# measurements (and this script would happily eat the whole card).
#
# To start:            touch runs/_card_repeat_armed
# To stop between arms: rm runs/_card_repeat_armed   (each arm re-checks it)
# Cost: 2 arms x --repeats 3 x ~15 min train + one scoring pass (~10-15 min).
# Keeps runs/_card_rep_<arm>_s<seed>.pt/.log as the evidence; nothing is deleted.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
ARMED="$AI/runs/_card_repeat_armed"
GUARD_INSTANCE=env127

DATA=runs/commander_bc3c.npz           # read-only corpus, never written
HELD=runs/abl/val_c4.npz               # held-out tier
CARD=runs/type_features.npz            # the carded arm's --rule-card value
EPOCHS=${EPOCHS:-20}
BATCH=${BATCH:-8}
LR=${LR:-3e-4}
EVAL_BATCH=${EVAL_BATCH:-64}
REPEATS=${REPEATS:-3}
SEED0=${SEED0:-0}
# arm tag -> --rule-card argument; nocard is the control, and it is literally
# P5's recipe, so P5 itself is the cross-check the repeats are judged against.
ARMS=(nocard card)

cd "$AI" || exit 1

if [ ! -f "$ARMED" ]; then
  echo "CARD_REPEAT_DISARMED no $ARMED -- touch it to start"
  exit 1
fi
[ -f "$DATA" ] || { echo "CARD_REPEAT_NO_DATA $DATA"; exit 2; }
[ -f "$HELD" ] || { echo "CARD_REPEAT_NO_HELD $HELD"; exit 2; }
[ -f "$CARD" ] || { echo "CARD_REPEAT_NO_CARD $CARD"; exit 2; }

# Preflight: the offline reproducibility gate has to be green, otherwise these
# six arms are six more unattributable draws.  rc=1 means the trainer stopped
# being reproducible -- do not spend the budget on top of that.
"$PY" env/test_bc_seed.py || { echo "CARD_REPEAT_PREFLIGHT seed-test failed -- abort"; exit 3; }

# Nothing else may be driving a match while this runs, and no other batch may
# start: the guard says GUARD_FREE or this script does not run.
check_free() {
  local what="$1"
  if [ ! -f "$ARMED" ]; then
    echo "CARD_REPEAT_DISARMED before $what -- stopping, $what not started"
    return 9
  fi
  "$PY" runs/_instance_guard.py --instance "$GUARD_INSTANCE" \
    || { echo "CARD_REPEAT_BUSY before $what -- guard refused, abort"; return 9; }
  return 0
}

check_free "driver" || exit 9
SEEDS=$(seq "$SEED0" $((SEED0 + REPEATS - 1)))
echo "CARD_REPEAT_RECIPE data=$DATA epochs=$EPOCHS batch=$BATCH lr=$LR no-balance=1 repeats=$REPEATS seeds=$SEED0..$((SEED0 + REPEATS - 1)) arm_nocard=--rule-card.none arm_card=--rule-card.$CARD"

train_arm() {
  local tag="$1" seed="$2" card_arg="$3"
  local out="runs/_card_rep_${tag}_s${seed}.pt"
  local log="runs/_card_rep_${tag}_s${seed}.log"
  check_free "train $tag seed=$seed" || return 9
  echo "=== CARD_REPEAT arm=$tag seed=$seed -> $out ==="
  "$PY" env/train_commander_bc_v2.py \
    --data "$DATA" --out "$out" \
    --no-balance --epochs "$EPOCHS" --batch-size "$BATCH" --lr "$LR" \
    --seed "$seed" --rule-card "$card_arg" > "$log" 2>&1
  local rc=$?
  echo "arm $tag seed=$seed rc=$rc log=$log"
  grep -a "COMMANDER_V2_BC_SEED\|COMMANDER_V2_BC_RULE_CARD\|COMMANDER_V2_BC_BALANCE\|COMMANDER_V2_BC_SAVED\|Traceback" "$log"
  [ "$rc" -ne 0 ] && return 8
  [ -f "$out" ] || { echo "CARD_REPEAT_NO_OUT $out"; return 8; }
  # The checkpoint must state its own seed and its own arm; a mismatch means the
  # arms are not what the log line says they are.
  "$PY" - "$out" "$seed" "$card_arg" <<'PYCHK'
import sys
import torch
path, seed, card = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ck = torch.load(path, map_location="cpu", weights_only=True)
got = ck.get("seed")
carded = ck.get("rule_card") is not None
want_carded = card != "none"
print("CHECKPOINT_ARTIFACT %s seed=%s(%s) carded=%s(%s) data=%s epochs_in_log"
      % (path, got, seed, carded, want_carded, ck.get("data")))
raise SystemExit(0 if (got == seed and carded == want_carded) else 1)
PYCHK
  return $?
}

MODELS=()
FAILS=0
for seed in $SEEDS; do
  for tag in "${ARMS[@]}"; do
    card_arg=none
    [ "$tag" = "card" ] && card_arg="$CARD"
    train_arm "$tag" "$seed" "$card_arg"
    rc=$?
    if [ "$rc" -ge 9 ]; then
      echo "CARD_REPEAT_ABORTED arm=$tag seed=$seed rc=$rc (disarmed or busy)"
      echo "CARD_REPEAT_INCOMPLETE arms_started=${#MODELS[@]}"
      exit 9
    fi
    if [ "$rc" -ne 0 ]; then
      echo "CARD_REPEAT_ARM_FAILED arm=$tag seed=$seed rc=$rc -- scoring the rest"
      FAILS=$((FAILS + 1))
      continue
    fi
    MODELS+=("--model" "${tag}_s${seed}=runs/_card_rep_${tag}_s${seed}.pt")
  done
done

if [ ${#MODELS[@]} -eq 0 ]; then
  echo "CARD_REPEAT_NOTHING_TO_SCORE failures=$FAILS"
  exit 4
fi

# One scoring pass over every arm, both tiers kept separate (never averaged
# across tiers).  P5 rides along as the deployed reference at the same recipe.
check_free "scoring" || exit 9
EVAL_LOG=runs/_card_rep_eval.log
if [ -f runs/commander_p5.pt ]; then
  MODELS+=("--model" "p5_ref=runs/commander_p5.pt")
fi
"$PY" runs/_abl_eval.py "${MODELS[@]}" \
  --val "in-corpus=$DATA" --val "held-out=$HELD" \
  --batch-size "$EVAL_BATCH" > "$EVAL_LOG" 2>&1
EVAL_RC=$?
echo "scoring rc=$EVAL_RC log=$EVAL_LOG"
[ "$EVAL_RC" -ne 0 ] && { grep -a "Traceback\|Error" "$EVAL_LOG" | tail -20; exit 5; }

# One line per (arm, seed), then the mean +- spread per arm the gate must be
# read on.  pred PRODUCE may be absent from the mix entirely -- a mode the
# masked argmax never picks prints no key, and that absence IS the collapse.
"$PY" - "$EVAL_LOG" "${ARMS[*]}" "$REPEATS" "$SEED0" <<'PYSUM'
import ast
import re
import statistics
import sys
from pathlib import Path

log_path, arms_spec, repeats, seed0 = (
    sys.argv[1], sys.argv[2].split(), int(sys.argv[3]), int(sys.argv[4]))
arms = arms_spec
text = Path(log_path).read_text(errors="replace").splitlines()

# (model, tier) -> metric -> value
rows: dict[tuple[str, str], dict[str, float]] = {}
for line in text:
    parts = line.split()
    if len(parts) < 3:
        continue
    model = tier = None
    for p in parts[:4]:
        if p.startswith("model="):
            model = p.split("=", 1)[1]
        elif p.startswith("tier="):
            tier = p.split("=", 1)[1]
    if model is None or tier is None:
        continue
    if line.startswith("ABL_EVAL "):
        for p in parts:
            if p.startswith("top1_item_id=") or p.startswith("top1_mode="):
                rows.setdefault((model, tier), {})[p.split("=", 1)[0]] = float(
                    p.split("=", 1)[1])
    elif line.startswith("ABL_MIX "):
        m = re.search(r"pred=(\{[^\n]*\})\s*$", line)
        if m:
            pred = ast.literal_eval(m.group(1))
            rows.setdefault((model, tier), {})["PRODUCE"] = float(
                pred.get("PRODUCE", 0.0))

METRICS = (("produce_in", ("in-corpus", "PRODUCE")),
           ("item_in", ("in-corpus", "top1_item_id")),
           ("item_held", ("held-out", "top1_item_id")),
           ("mode_in", ("in-corpus", "top1_mode")))

missing = 0
for seed in range(seed0, seed0 + repeats):
    for arm in arms:
        model = "%s_s%d" % (arm, seed)
        vals = {}
        for name, (tier, key) in METRICS:
            got = rows.get((model, tier), {}).get(key)
            if got is None:
                missing += 1
            else:
                vals[name] = got
        if len(vals) < len(METRICS):
            print("CARD_REPEAT_ARM arm=%s seed=%d INCOMPLETE have=%s"
                  % (arm, seed, sorted(vals)))
            continue
        print("CARD_REPEAT_ARM arm=%s seed=%d %s"
              % (arm, seed,
                 " ".join("%s=%.3f" % (n, vals[n]) for n, _ in METRICS)))

if (p5 := rows.get(("p5_ref", "in-corpus"), {})):
    ho = rows.get(("p5_ref", "held-out"), {})
    held = ("held_top1_item_id=%.3f" % ho["top1_item_id"]
            if "top1_item_id" in ho else "held_top1_item_id=n/a")
    print("CARD_REPEAT_REF model=p5_ref %s %s"
          % (" ".join("in_%s=%.3f" % (k, v) for k, v in sorted(p5.items())),
             held))

print("CARD_REPEAT_SUMMARY arms=%d repeats=%d seeds=%d..%d"
      % (len(arms), repeats, seed0, seed0 + repeats - 1))
means = {}
for arm in arms:
    for name, (tier, key) in METRICS:
        vals = [rows[("%s_s%d" % (arm, seed), tier)][key]
                for seed in range(seed0, seed0 + repeats)
                if key in rows.get(("%s_s%d" % (arm, seed), tier), {})]
        if not vals:
            means[(arm, name)] = None
            print("CARD_REPEAT arm=%s %s=NO_DATA" % (arm, name))
            continue
        spread = (max(vals) - min(vals) if len(vals) > 1 else 0.0)
        means[(arm, name)] = statistics.fmean(vals)
        print("CARD_REPEAT arm=%s n=%d %s mean=%.3f spread=%.3f min=%.3f max=%.3f"
              % (arm, len(vals), name, statistics.fmean(vals), spread,
                 min(vals), max(vals)))

if len(arms) == 2 and all(means.get((a, n)) is not None
                          for a in arms for n, _ in METRICS):
    d = {n: means[(arms[1], n)] - means[(arms[0], n)] for n, _ in METRICS}
    # The plan's registered bars, echoed so the reader does not have to recall
    # them; the verdict is the controller's, not this script's.
    print("CARD_REPEAT_DELTA %s carded_minus_cardless bars_registered="
          "produce>=+0.05 item_in>=-0.02"
          % " ".join("%s=%+.3f" % (n, d[n]) for n, _ in METRICS))

if missing:
    print("CARD_REPEAT_MISSING cells=%d" % missing)
    sys.exit(6)
PYSUM
SUM_RC=$?

echo "=== CARD_REPEAT_DRIVER_DONE failures=$FAILS sum_rc=$SUM_RC eval=$EVAL_LOG ==="
[ "$FAILS" -eq 0 ] || exit 7
exit "$SUM_RC"
