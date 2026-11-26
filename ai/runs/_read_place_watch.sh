#!/bin/bash
# Readout for the placement-mode probe: the DLL's own per-event line plus the
# python-side accepted/refused counts, one block per instance.
for n in "$@"; do
  L=/mnt/c/Projects/hsjj/ai/instances/$n/ra2yrcpp.log
  echo "== $n"
  grep -a 'PLACE_WATCH' "$L" | tail -6 | tr -d '\000\015'
done
