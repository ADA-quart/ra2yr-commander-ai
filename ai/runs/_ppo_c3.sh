#!/bin/bash
# Stage C, third attempt: PPO from the bc5 prior on long matches.
#
# WHY THIS RUN EXISTS (2026-10-23): the route's "no PPO before a P5 win" gate was
# designed on the premise that imitation could clear the acceptance bar.  That premise
# is now falsified by measurement: the rule teacher itself is 0/N vs AIDifficulty 0
# (target21-25, S3 arms 3601/1363/3267 all losses), so any BC prior inherits a policy
# that cannot win.  The user lifted the gate and made PPO the main line.  Nothing else
# about the fairness contract changes: same observation tensor, same masks, no
# handicap, ordinary LAN player process.
#
# DIFFERENCE FROM c2: the warm start is runs/bc5_prior_s2.pt (bc5 corpus is the newest
# clean collection: production/placement channels fixed, HARVEST dropped from the mask,
# SCOUT/NOOP supervised).  BC6's mode-weighted priors failed their pre-registered gate
# and are not used.  Reward, episode length, optimizer settings and arms are c2's.
#
# PREREQUISITES (aborts on all of them):
#   runs/bc5_prior_s2.pt -- exists; global_dim 16, card-less (matches this trainer).
#   no live gamemd process -- see the mid-batch edit rule below.
#
# MID-BATCH EDIT RULE: do not touch env/native_commander_adapter.py,
# env/commander_teacher.py or env/eval_commander_v2.py while any episode loop is live.
#
# TIMING (measured 2026-10-23 19:30 on the first c3 launch, not assumed): the policy
# issues move orders often, and every order re-runs army pathing, so the engine drops
# from ~60 fps to ~15 fps and a decision advances ~14.4 frames -> ~1.1 decisions/s.
# That is 6x slower than the 6.2 dec/s this script used to quote (a teacher/collection
# figure with few move orders), and it makes c2's --max-episode-s 1300 truncate an
# episode at ~1300 decisions -- exactly the c1 failure #96 exists to catch.  Hence
# --max-episode-s 7000: a 6000-decision episode needs ~91 min.  --minutes 300 buys
# ~3 episodes per arm; the trainer saves a checkpoint after every episode, so arm
# checkpoints are available even if the wall clock stops the run early.
# ARMS: env3/env4; env1/env2 stay free for the judge.
#
# VERDICTS (pre-registered; same list c2 carried, plus the one the goal needs):
#   96. Episodes are the right length: median PPO_EPISODE dec >= 5000, no episode
#       stopped at the decision limit below 2000.
#   97. No HARVEST in any episode's modes= (mask-drop regression check).
#   98. Healthy train: finite entropy/bc_kl, approx_kl <= ~0.02, clip_fraction < 0.3.
#   99. Outcome signal: at least one PPO_EPISODE outcome=win, and that win's dec >= 5000.
#       This is the goal-facing criterion; a win at decision 700 is an early death.
#  100. Economy under the learned policy: BUILD presses appear in modes= and the bank
#       is not flat-zero while mobile climbs.
#  101. No OPENING_TIMEOUT storm / DEAD_INSTANCE; every PPO_RESTART reaches a placement.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=ppo_c3
INIT=${INIT:-runs/bc5_prior_s2.pt}
ARMS=${ARMS:-"env3:555 env4:777"}
MINUTES=${MINUTES:-300}
DLIMIT=${DLIMIT:-6000}
MAXEP_S=${MAXEP_S:-7000}

echo "===== ${TAG} preflight $(date) ====="
[ -f "$INIT" ] || { echo "MISSING-INIT-$INIT"; exit 1; }
for A in $ARMS; do
  i=${A%%:*}
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 0 ] || { echo "RESIDUAL-GAMEMD-ABORT"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/train_commander_ppo_v2.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
"$PY" env/_commander_teacher_test.py || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }
echo "compile=OK init=$INIT minutes=$MINUTES decision_limit=$DLIMIT max_episode_s=$MAXEP_S"
echo "est_s_per_episode=$(( DLIMIT * 16 / 100 ))  est_episodes_per_arm=$(( MINUTES * 60 / ( DLIMIT * 16 / 100 + 40 ) ))"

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
echo "===== PPO_C3 DONE $(date) ====="
