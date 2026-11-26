#!/bin/bash
# 4 instances x 2 short episodes: does the fixed item legality path ever buy a
# unit in a real match?
#
# probe_legal (2026-10-21) showed the mask and the blacklist work but bought
# nothing: 200 decisions pressed ids 412..482 -- War Miner, Truck, DeathDummy,
# YDUM, ZZZ Useless, APACHE -- every one refused, money climbed 14197 -> 15000
# and limbo stayed 0.  Two causes, both now fixed: `Cost=0` catalog junk passed
# the price filter as free (rulesmd: TRUCKA/PTRUCK Cost=0 TechLevel=-1,
# DeathDummy has no Cost key), and scanning the mask in id order reached only
# vehicles/aircraft because the infantry sit above id 482.
#
# One batch instead of one episode, because the verdict is a single bit per
# episode: does money ever fall on a press.  Reported per map.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
TAG="${1:-confirm4}"
STEPS="${2:-200}"
EPS="${3:-2}"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/dagger_${TAG}_${INST}.out.log
  : > "$LOG"
  for EP in $(seq 1 "$EPS"); do
    echo "===== ${TAG} ${INST} ${MAP} ep=${EP} =====" >> "$LOG"
    RA2_REWARD_BUILD_BONUS=0 "$PY" env/dagger_commander.py \
      --instance "$INST" --map "$MAP" --exec teacher \
      --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
      --ai-difficulty 0 --handicap 0 \
      --scenario none --frame-skip 10 \
      --out "runs/dagger_${TAG}_${INST}_ep${EP}.npz" >> "$LOG" 2>&1
  done
  echo "===== ${TAG} ${INST} DONE =====" >> "$LOG"
}

run_worker env1 arctic_circle &
run_worker env2 arctic_circle &
run_worker env3 dry_heat &
run_worker env4 dry_heat &
wait
echo "===== CONFIRM4 DONE ====="
