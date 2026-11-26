#!/bin/bash
# Stage C training on the fixed environment: PPO from the bc2 prior, in matches long
# enough to produce the evidence goal item (3) actually asks for.
#
# WHY c1 CANNOT COUNT (both facts are in its own log, runs/ppo_c1_env1.out.log):
#   * it ran `--decision-limit 2000 --max-episode-s 900`, so no episode could ever
#     reach the 6000-decision length the pass line is stated in;
#   * it was trained through the adapter before the `_queue_is_full` ownership fix
#     (build4 measured the phantom: 12 probe windows of Chrono Ivan at fac=0 busy=0
#     queued=0, `ready` 10 -> 2, base razed at 771).  Its last episode is the proof:
#     `PPO_EPISODE ep=18 outcome=loss dec=828 modes={'HARVEST': 223, 'DEPLOY': 344}`
#     -- the policy learned to re-issue orders the execution layer was refusing.
# So c1's 0 wins are an environment measurement, not a ceiling on the route, and c2
# has to re-run rather than be extended.
#
# PREREQUISITES THIS SCRIPT ASSUMES (it aborts on all of them):
#   runs/commander_bc2.pt  -- the BC warm start retrained on the bc2 corpus collected
#                             after build5's storm fix, build6's BUILD channel and the
#                             HARVEST mask drop (task #66).  Distilling the pre-fix
#                             corpus again would teach the new env the old mistakes.
#   no live gamemd process -- see the mid-batch-edit rule below.
#
# MID-BATCH EDIT RULE: do not touch env/native_commander_adapter.py,
# env/commander_teacher.py or env/eval_commander_v2.py while any episode loop is live.
# dagger_commander.py:35 imports `choose` from eval_commander_v2, and every next
# episode is a fresh python process, so an edit lands in the middle of a batch and the
# batch measures two environments at once.
#
# TIMING: ~6.2 decisions/s measured, so 6000 decisions = ~970 s = ~16 min per episode
# per instance, plus a process restart.  `--max-episode-s 1300` keeps the wall clock
# from truncating the long matches (900 < 970 was what capped c1's episodes at ~830),
# and `--minutes 260` buys ~15 episodes per arm.  2 arms in parallel on env3/env4
# because env1/env2 must stay free for _c2_judge.sh, which is the instrument that
# scores this run.
#
# Verdicts:
#   96. Episodes are the right length: the median `PPO_EPISODE dec=` over the run is
#       >= 5000, and no episode reports a decision-limit stop below 2000.  This is the
#       single check that separates c2 from c1; if it fails, nothing else here is
#       evidence about a long match.
#   97. No HARVEST in any episode's `modes=` (iron rule, task #42/#66): the mode must
#       not even be offered by the mask.  Any count means the mask drop regressed and
#       the collected data is stale again.
#   98. The prior is used: early episodes keep `bc_kl` and entropy finite (no NaN) and
#       `approx_kl` <= ~0.02 with `clip_fraction` < 0.3 -- the standard healthy-train
#       four (approx_kl / clip_fraction / entropy / outcome), read ONCE per AGENTS.md,
#       not per episode.
#   99. Outcome signal appears: at least one `PPO_EPISODE outcome=win` across the run,
#       and the win's `dec=` >= 5000.  A win at decision 700 is the old build4 death
#       arriving earlier.
#  100. Economy works under the learned policy: in the winning/longest episodes the
#       bank is not flat-zero while `mobile` climbs, and BUILD presses appear in
#       `modes=` (the prior's scaling channel has to survive RL or the policy is only
#       a unit-spammer).
#  101. No DAGGER/PPO restart anomalies: no OPENING_TIMEOUT storm, no DEAD_INSTANCE,
#       and every PPO_RESTART is followed by a fresh opening that reaches a placement
#       (a restart that loses the opening three times in a row is the in-place-reload
#       failure mode, not a reset).
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=ppo_c2
INIT=${INIT:-runs/commander_bc2.pt}
ARMS=${ARMS:-"env3:555 env4:777"}
MINUTES=${MINUTES:-260}
DLIMIT=${DLIMIT:-6000}
MAXEP_S=${MAXEP_S:-1300}

echo "===== ${TAG} preflight $(date) ====="
[ -f "$INIT" ] || { echo "MISSING-INIT-$INIT (bc2 retrain must land first)"; exit 1; }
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
echo "===== PPO_C2 DONE $(date) ====="
