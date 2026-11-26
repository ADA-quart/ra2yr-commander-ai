#!/bin/bash
# bc2: re-collect the teacher corpus through the FIXED production/BUILD channels, so
# that the stage-C prior is not imitating a dead button.
#
# Why the existing prior cannot carry stage C (offline audit of runs/commander_fix1.npz,
# the 3698-sample corpus behind runs/commander_bc_fix1.pt):
#   * 125 runs of >=3 consecutive identical (mode,item_id) labels cover 933/3698 = 25%
#     of the corpus, longest 19 samples (~152 frames hammering one item).  Those are
#     the `_queue_is_full` phantom (#65) and they were recorded because the only skip
#     gate in the recorder is `scenario-skip:` (dagger_commander.py:386) -- mask
#     validity, not landing -- so a press that moved no credit and produced nothing
#     still became a label.
#   * mode distribution ATTACK 2289 (62%) / PRODUCE 972 / DEFEND 320 / BUILD 61 (1.6%)
#     / DEPLOY 52 / HARVEST 4.  A prior that sees BUILD at 1.6% cannot produce base
#     scaling, and 62% ATTACK is what PPO c1 turned into (0 wins, 780-890 decisions).
#   * the corpus is also *stale*: `dagger:harvest-low-army` and `dagger:assign-idle-miner`
#     appear in its reason column but no longer exist anywhere in env/*.py, and two of
#     the four HARVEST labels carry an explicit miner `unit_slot` (25, 29).  Execution
#     refused them -- `_select_units` drops miner slots for every group mode including
#     SLOT (native_commander_adapter.py:636) -- yet they were labelled anyway, because
#     HARVEST stays mask-legal whenever `ore_cells` and any mobile slot exist, and
#     `_mobile_slots` includes miners (native_commander_adapter.py:500).
#
# PREREQUISITES -- do not launch before all three are green:
#   1. build5 verdict 66/67 passed (`_queue_is_full` only answers for own rows).
#   2. build6 verdict 71 passed (`_already_producing` no longer masks every structure
#      while the yard row is busy, so `build-role` can rebuild a lost role).
#   3. HARVEST dropped from `mask["mode"]` in `_build_mask`.  The mode stays in the
#      contract, it is just never legal: the teacher has no harvest rule left, every
#      order it would produce selects zero units, and the economy demonstrably does not
#      need our click (build4: zero HARVEST presses, miners=[74] loads=[15.0], bank
#      12600 -> 18600).  Verdict 81 is the falsifiable test of that claim.
#
# 4 instances x 4 episodes = 16 full matches, same recipe as _collect_econfix1.sh
# (env1/env2/env3 on arctic_circle, env4 on dry_heat in the accepted fix1 run), but on
# the post-fix code and with the 6000-decision horizon the acceptance criteria need.
# Wall estimate: a surviving 6000-decision episode is ~16 min, 4 in series per instance
# is ~65 min; budget ~75 min plus map load.
#
# Verdicts:
#   81. HARVEST is gone and nothing was lost by dropping it: `label_mode==4` count == 0
#       in every episode file and in the merged corpus, `exec=HARVEST` == 0 in all logs,
#       while the bank still rises in >= 12 of 16 episodes.
#   82. The storm is gone: longest same-(mode,item_id) streak <= 6 samples, and the
#       share of samples inside a >=3 streak falls from 25% (fix1) to < 5%.
#   83. The corpus can teach a base: BUILD share > 5% of labels (fix1: 1.6%), and the
#       merge report shows raw -> usable -> train counts (no silent dropping).
#   84. Outcomes are present: bc2 must carry win/loss/timeout outcome labels instead of
#       fix1's `{'unknown': 3698}`, otherwise stage C has no win-rate measurement at all.
#   85. Arms are alive: >= 12 of 16 episodes end on a real DAGGER_TERMINAL, with no
#       DAGGER_OPENING_TIMEOUT, no DEAD_INSTANCE and no exit=5 connect-failure arm.
#   86. Quantity: merged corpus >= 6000 samples (fix1 was 3698 at 8 episodes).
#
# After it finishes: read runs/merge_bc2.report.json, then re-run BC warm start on the
# merged file (see the command echoed at the end) before any stage-C PPO.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
TAG=bc2
EPS=4
STEPS=6000

echo "===== ${TAG} preflight $(date) ====="
for i in env1 env2 env3 env4; do
  m=$(md5sum instances/$i/libra2yrcpp.dll | cut -d' ' -f1)
  echo "$i md5=$m $([ "$m" = "$CANON" ] && echo OK || echo MISMATCH-ABORT)"
  [ "$m" = "$CANON" ] || exit 1
done
N=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')
echo "gamemd_before=$N"
[ "${N:-9}" -le 0 ] || { echo "RESIDUAL-GAMEMD-ABORT ($N alive -- c1 or a build batch is still up)"; exit 1; }
"$PY" -m py_compile env/actions.py env/ra2_env.py env/dagger_commander.py \
  env/native_commander_adapter.py env/commander_teacher.py || exit 1
"$PY" env/_commander_teacher_test.py || { echo "OFFLINE-SUITE-FAILED-ABORT"; exit 1; }
# Guard 3 must be in the tree before collecting, or bc2 inherits the same junk class.
if "$PY" - <<'EOF'
import pathlib, sys
src = pathlib.Path("env/native_commander_adapter.py").read_text(encoding="utf-8")
sys.exit(0 if 'CommandMode.HARVEST] = 1' in src else 1)
EOF
then
  echo "HARVEST-STILL-OFFERED-ABORT (drop it from mask[\"mode\"] first)"
  exit 1
fi
echo "preflight=OK"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} diff=0 =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 "$PY" -u env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
    echo "===== ${TAG} ${INST} ep=${EP} exit=$? =====" >> "$LOG"
  done
}

run_worker env1 arctic_circle &
run_worker env2 arctic_circle &
run_worker env3 dry_heat &
run_worker env4 dry_heat &
wait
echo "===== ${TAG} COLLECTED $(date) ====="

"$PY" -u env/merge_commander.py \
  --data runs/dagger_${TAG}_env*_ep*.npz \
  --out runs/commander_${TAG}.npz \
  --report runs/merge_${TAG}.report.json

echo "next: $PY -u env/train_commander_bc_v2.py --data runs/commander_${TAG}.npz \\"
echo "        --out runs/commander_${TAG}.pt --epochs <as fix1>  # after reading merge_${TAG}.report.json"
echo "===== ${TAG} DONE $(date) ====="
