#!/bin/bash
# One short episode to confirm the item-legality fix lands in a real match.
#
# The probe match (probe_produce) showed what the old mask did: it offered 561
# price-only items, the teacher pressed Allied Construction Vehicle every step,
# the ring accepted it, and the engine silently did nothing -- money climbed,
# limbo stayed 0, the army decayed.  The mask now drops items whose native
# `prerequisites` I do not satisfy and blacklists any item whose accepted press
# shows no money fall and no limbo object within 20 decisions.
#
# Verdict needs three numbers from DAGGER_STATE/DAGGER_PROD at once: money falls
# at least once, limbo>0, mobile rises.  Anything else and the fix is wrong.
cd /c/Projects/hsjj/ai || exit 1
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
LOG=runs/probe_legal.out.log
RA2_REWARD_BUILD_BONUS=0 "$PY" env/dagger_commander.py \
  --instance env127 --map dry_heat --exec teacher \
  --steps 200 --sample-every 8 --units 8 --ai-players 1 --ai-difficulty 0 \
  --handicap 0 --scenario none --frame-skip 10 \
  --out runs/probe_legal.npz > "$LOG" 2>&1
echo "===== PROBE LEGAL DONE =====" >> "$LOG"
