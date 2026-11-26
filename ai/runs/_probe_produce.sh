#!/bin/bash
# One short episode to localise why every PRODUCE order is dropped.
#
# 8 econfix2 episodes pressed item 402 (a vehicle) for up to 1500 decisions:
# money went 14200 -> 22700 without ever falling, the army decayed 15 -> 5, and
# the item mask was a constant 561 legal entries (a price filter only).  The
# ring answered commands>0 every time, so nothing in the data can tell the
# difference between "the engine refused", "no factory for that queue" and
# "the factory was already full".
#
# DAGGER_PROD now prints, every 50 decisions: the pressed item's name, how many
# items the mask calls legal, how many own factory rows there are, how many are
# busy, how deep the queues are, how many of my objects are in limbo, and the
# names of my buildings.  One of those five has to be wrong; this says which.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
LOG=runs/probe_produce.out.log
RA2_REWARD_BUILD_BONUS=0 "$PY" env/dagger_commander.py \
  --instance env127 --map dry_heat --exec teacher \
  --steps 400 --sample-every 8 --units 8 --ai-players 1 --ai-difficulty 0 \
  --handicap 0 --scenario none --frame-skip 10 \
  --out runs/probe_produce.npz > "$LOG" 2>&1
echo "===== PROBE DONE =====" >> "$LOG"
