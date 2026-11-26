#!/bin/bash
# Read-only build5 verdict summary (verdicts 66-70 in runs/_teacher_build5.sh).
cd /c/Projects/hsjj/ai || exit 1
for i in env127 env4 env3 env5; do
  L=runs/dagger_build5_$i.out.log
  echo "##### $i  size=$(stat -c%s "$L" 2>/dev/null) ep_exit=$(grep -c 'exit=' "$L" 2>/dev/null)"
  [ -f "$L" ] || { echo "  NO_LOG"; continue; }
  echo "  qfull1_refusals: $(grep -oE 'item=[A-Za-z ()]+ cost=[0-9]+ money0=[0-9]+ money=[0-9]+ qfull=1' "$L" | awk '{print $1}' | sort | uniq -c | sort -rn | head -6 | tr '\n' ' ')"
  echo "  real_bans(qfull=0): $(grep -oE 'item=[A-Za-z ()]+ cost=[0-9]+.*qfull=0' "$L" | awk '{print $1}' | sort -u | tr '\n' ' ')"
  echo "  trajectory: $(grep -oE 'DAGGER_PROD step=[0-9]+ press=[A-Za-z ()]+ legal=[0-9]+ illegal=[0-9]+ fac=[0-9]+ busy=[0-9]+ queued=[0-9]+' "$L" | sed -E 's/DAGGER_PROD //; s/press=([A-Za-z ()]+) /\1 /' | tail -8 | tr '\n' '|')"
  echo "  money/mobile: $(grep -oE 'DAGGER_STATE step=[0-9]+ money=[0-9]+ mobile=[0-9]+ down=[0-9]+ ready=[0-9]+' "$L" | sed -E 's/DAGGER_STATE step=/s/; s/DAGGER_STATE //' | tail -6 | tr '\n' '|')"
  echo "  terminal: $(grep -oE 'DAGGER_TERMINAL step=[0-9]+ .*' "$L" | cut -c1-150 | tr '\n' '|')"
  echo "  bad: timeout=$(grep -c DAGGER_OPENING_TIMEOUT "$L") restart=$(grep -c DAGGER_RESTART "$L") dead_inst=$(grep -c -i 'DEAD_INSTANCE\|connect failed' "$L") harvest=$(grep -cE "exec=HARVEST" "$L") err=$(grep -c ERROR "$L")"
  echo "  reasons: $(grep -oE 'DAGGER_REASONS .*' "$L" | tail -2 | tr '\n' '|')"
done
echo "gamemd_now=$(powershell -NoProfile -Command '(Get-Process gamemd-spawn-ra2yrcpp -ErrorAction SilentlyContinue | Measure-Object).Count' | tr -d '\r')"
