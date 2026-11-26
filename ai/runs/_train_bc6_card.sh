#!/bin/bash
# bc6: 45-column rule-card A/B on the unchanged bc5 corpus.
#
# Pre-registered as O1-O5 in docs/route-2026.md BEFORE the first run (2026-10-24):
# arm A = the existing card-less bc5 priors (same corpus, recipe, seeds, split);
# arm B = three carded runs whose only difference is --rule-card.
# O1 no single-class collapse, O2 NOOP learned, O3 held-out not worse,
# O4 PRODUCE not starved, O5 carded item top-1 >= card-less mean - 0.02.
# Any fail -> the card does not go into PPO; report numbers and stop.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG=bc6
CORPUS=runs/commander_bc5.npz
CARD=runs/type_features.npz
EPOCHS=8
BATCH=8
LR=3e-4
SEEDS="0 1 2"
TRAIN=runs/abl/train_bc5.npz
VAL=runs/abl/val_bc5.npz
EVAL_LOG=runs/bc6_card_eval.log

say() { echo "===== ${TAG} $* $(date '+%H:%M:%S') ====="; }

[ -f "$CORPUS" ] || { say "NO_CORPUS $CORPUS"; exit 2; }
[ -f "$CARD" ] || { say "NO_CARD $CARD"; exit 2; }
for S in $SEEDS; do
  [ -f "runs/bc5_prior_s${S}.pt" ] || { say "NO_CONTROL seed=$S"; exit 2; }
done

say "GATES"
"$PY" runs/_check_corpus_gates.py --npz "$CORPUS"
[ $? -eq 0 ] || { say "BLOCKED corpus fails gates"; exit 3; }

say "SPLIT (same recipe as bc5: games grouped, seed 7)"
"$PY" runs/_abl_slice.py --in "bc5=${CORPUS}" --val-frac 0.15 --seed 7 \
  || { say "SPLIT_FAIL"; exit 4; }

for S in $SEEDS; do
  say "TRAIN carded seed=$S -> runs/${TAG}_card_s${S}.pt"
  "$PY" -u env/train_commander_bc_v2.py --data "$TRAIN" \
    --out "runs/${TAG}_card_s${S}.pt" --epochs "$EPOCHS" \
    --batch-size "$BATCH" --lr "$LR" --no-balance \
    --rule-card "$CARD" --seed "$S" \
    > "runs/_${TAG}_card_s${S}.out.log" 2>&1
  rc=$?
  say "TRAIN seed=$S rc=$rc"
  [ -f "runs/${TAG}_card_s${S}.pt" ] || { say "NO_OUT seed=$S rc=$rc"; exit 5; }
done

say "EVAL card vs card-less"
ARGS=()
for S in $SEEDS; do
  ARGS+=("--model" "c${S}=runs/${TAG}_card_s${S}.pt")
  ARGS+=("--model" "n${S}=runs/bc5_prior_s${S}.pt")
done
"$PY" runs/_abl_eval.py "${ARGS[@]}" \
  --val "in-corpus=${TRAIN}" --val "held-out=${VAL}" \
  --batch-size 64 > "$EVAL_LOG" 2>&1
rc=$?
say "EVAL rc=$rc log=$EVAL_LOG"
[ $rc -eq 0 ] || { grep -a "Traceback\|Error" "$EVAL_LOG" | tail -10; exit 6; }

"$PY" runs/_bc6_read.py "$EVAL_LOG"
VRC=$?
if [ $VRC -ne 0 ]; then
  say "STOP: card A/B failed a pre-registered bar; the card does not enter PPO"
  exit $VRC
fi
say "DONE card authorized for PPO warm start"
