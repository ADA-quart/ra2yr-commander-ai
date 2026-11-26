#!/usr/bin/env bash
# c3b: the same pre-registered PPO recipe as _ppo_c3.sh, on the two instances c3
# left free (env1/env2).  This is replication, not a new experiment: 4 independent
# seeds of one recipe give the batch the >=3-seed variance the ledger requires
# before any A/B, and four shots at a long-match win in the same five hours.
#
# Only difference from _ppo_c3.sh: the preflight cannot demand "zero gamemd" here,
# because env3/env4 are training arms in the live c3 batch.  It gates per instance
# with runs/_instance_guard.py instead, plus the same md5 check.
#
# Verdicts: identical to c3's #96-101 (long episodes, no HARVEST, healthy train,
# at least one win with dec >= 5000, BUILD survives, no restart storm).  Read c3 and
# c3b together; do not pool seeds into one win count without reporting per-arm.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=ppo_c3b
INIT=${INIT:-runs/bc5_prior_s2.pt}
ARMS=${ARMS:-"env1:111 env2:222"}
MINUTES=${MINUTES:-300}
DLIMIT=${DLIMIT:-6000}
MAXEP_S=${MAXEP_S:-7000}

echo "===== ${TAG} preflight $(date) ====="
[ -f "$INIT" ] || { echo "MISSING-INIT-$INIT"; exit 1; }
for A in $ARMS; do
  i=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$i" || { echo "GUARD-BUSY-$i"; exit 1; }
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
"$PY" -m py_compile env/train_commander_ppo_v2.py env/native_commander_adapter.py || exit 1
echo "compile=OK init=$INIT minutes=$MINUTES decision_limit=$DLIMIT max_episode_s=$MAXEP_S"

run_worker() {
  local INST=$1 SEED=$2
  local LOG=runs/ppo_${TAG}_${INST}.out.log
  : > "$LOG"
  echo "===== ${TAG} ${INST} seed=${SEED} =====" >> "$LOG"
  RA2_REWARD_BUILD_BONUS=0 "$PY" -u env/train_commander_ppo_v2.py \
    --instance "$INST" --init "$INIT" \
    --ai-players 1 --ai-difficulty 0 --units 8 --frame-skip 10 --handicap 0 \
    --decision-limit "$DLIMIT" --max-episode-s "$MAXEP_S" --max-episodes 40 \
    --minutes "$MINUTES" --epochs 2 --minibatch 64 --lr 3e-5 \
    --gamma 0.995 --lam 0.95 --clip 0.2 --entropy 0.001 --bc-kl 0.1 \
    --value-warmup-episodes 1 --restart-mode process --opening-timeout 300 \
    --seed "$SEED" \
    --out "runs/commander_ppo_${TAG}_${INST}.pt" \
    --log "runs/ppo_${TAG}_${INST}.jsonl" >> "$LOG" 2>&1
  echo "===== ${TAG} ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  run_worker "${A%%:*}" "${A##*:}" &
done
wait
echo "===== PPO_C3B DONE $(date) ====="
