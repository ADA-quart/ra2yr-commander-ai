#!/bin/bash
# Stage C, first batch: outcome-driven PPO fine-tuned from the clean BC prior.
#
# Route A->B->C as approved (memory: ra2-route-decision-2026-10-20).  B is done:
# the teacher's economy works (18.7K~21.4K banked, task #42/#45/#52) and the
# zero-harvester-intervention data is trained up in runs/commander_bc_fix1.pt
# (3698 samples from runs/commander_fix1.npz, stamped 03:21).  What B cannot do
# is win: the base is overrun at ~1750~2200 decisions, the War Factory dies and
# legal=0 means nothing can be re-produced -- and re-producing it is exactly the
# BUILD action that probe6/7/8/9/10 have not made land.  So C stops trying to
# imitate a teacher that loses and optimises the result directly, with the BC
# checkpoint as the policy prior and a KL leash (--bc-kl 0.1) so the fine-tune
# cannot drift into random-action land.
#
# Learning horizon is 2000 decisions per episode, not 6000: 1500 decisions cost
# 241 s on one instance (memory: ra2-throughput-bottleneck), so a 6000-decision
# game is ~16 min of *play* plus a process restart, i.e. ~3-4 episodes/hour/
# instance, which is too few samples to learn from.  Two independent replicates
# on two instances, canonical build md5 406943897aba300b8f0ad354eca653e3:
#   env1  --seed 123  runs/commander_ppo_c1_env1.pt
#   env2  --seed 321  runs/commander_ppo_c1_env2.pt
# Both vs one AIDifficulty=0 (easy) sparring computer -- easy is the tier that
# gives a clean "can it convert economy into wins at all" signal (memory:
# ra2-ai-difficulty-tiers; difficulty 2 is reserved for the judging batch).
# --restart-mode process, never inplace (memory: ra2-inplace-restart-unreliable,
# 3/3 opening losses).
#
# Verdicts (this batch is pass/fail, not "let's see"):
#   43. Both workers must produce >= 12 completed episodes in the 150-minute
#       window.  Fewer means the episode length/restart mix is wrong and the
#       gradient signal is not the bottleneck -- fix throughput before reading
#       any curve.
#   44. The jsonl must carry a per-episode outcome (terminal_kind / win flag from
#       task #50).  If every record is a timeout with no outcome field, this
#       batch only bought throughput and the win-rate judgement has to be made
#       with env/eval_commander_v2_harness.py instead.
#   45. approx_kl stays under ~0.02 and entropy does not collapse to ~0 in the
#       first 10 updates; the BC KL term must be non-zero -- otherwise --bc-kl
#       never bound the policy and the checkpoint is not "BC prior + result
#       driven", it is a cold start.
#   46. Zero harvester orders anywhere, ever (iron rule: 矿车绝对不能再干涉).
#       Grep the logs for HARVEST/DFEND-style unit orders on the miner; a hit
#       voids the batch.
#   47. Learning signal: ep_rew_mean over the last third of episodes > first
#       third on at least one replicate.  If both are flat and the win rate at
#       the end is still 0/24, stage C is not producing a winner from a working
#       economy and the loss is a *tactics* gap -- report it, do not silently
#       start a second 2.5 h run.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3

echo "===== ppo_c1 preflight $(date) ====="
tasklist | grep -ci gamemd-spawn | tr -d '\r' | xargs -I{} echo "residual gamemd-spawn procs: {}"
for i in env1 env2; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done

run_worker() {
  local INST=$1 SEED=$2
  local LOG=runs/ppo_c1_${INST}.out.log
  : > "$LOG"
  echo "===== ppo_c1 ${INST} seed=${SEED} =====" >> "$LOG"
  "$PY" -u env/train_commander_ppo_v2.py \
    --instance "$INST" --init runs/commander_bc_fix1.pt \
    --ai-players 1 --ai-difficulty 0 --units 8 --frame-skip 10 \
    --decision-limit 2000 --max-episode-s 900 --max-episodes 60 \
    --minutes 150 --epochs 2 --minibatch 64 --lr 3e-5 \
    --gamma 0.995 --lam 0.95 --clip 0.2 --entropy 0.001 --bc-kl 0.1 \
    --value-warmup-episodes 1 --restart-mode process --opening-timeout 300 \
    --seed "$SEED" \
    --out "runs/commander_ppo_c1_${INST}.pt" \
    --log "runs/ppo_c1_${INST}.jsonl" >> "$LOG" 2>&1
  echo "===== ppo_c1 ${INST} DONE =====" >> "$LOG"
}

run_worker env1 123 &
run_worker env2 321 &
wait
echo "===== PPO_C1 DONE $(date) ====="
