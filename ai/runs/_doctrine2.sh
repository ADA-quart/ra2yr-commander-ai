#!/usr/bin/env bash
# doctrine2 (#278-281): is doctrine1 env1's 4000-step survival real or one draw?
#
# defense1 reverted the two defence changes it added; this batch changes
# nothing.  It runs the doctrine on both maps twice each so the arctic arm has
# three samples (doctrine1 env1 + these two) before any conclusion is drawn
# from a single match.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle env3:arctic_circle env2:dry_heat env5:dry_heat"
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== DOC2 $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("DOC2_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK steps=$STEPS miner_cap=$CAP factory_target=$FAC arms=4"

run_worker() {
  local INST=$1 MAP=$2
  local LOG=runs/doc2_${INST}.out.log
  : > "$LOG"
  echo "===== DOC2 ${INST} ${MAP} steps=${STEPS} doctrine=1 =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/doc2_${INST}.npz" >> "$LOG" 2>&1
  echo "===== DOC2 ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP <<< "$A"
  run_worker "$INST" "$MAP" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP <<< "$A"
  echo "--- $INST ${MAP}"
  grep -a "DAGGER_TERMINAL" "runs/doc2_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #278-280 reads")
for inst in ("env1", "env3", "env2", "env5"):
    try:
        text = open("runs/doc2_%s.out.log" % inst, errors="replace").read().splitlines()
    except OSError:
        continue
    last_step = 0
    peak_army = 0
    eb3000 = "-"
    army3000 = "-"
    for line in text:
        if not line.startswith("DAGGER_DEF "):
            continue
        m = dict(re.findall(r"(\w+)=(\S+)", line))
        step = int(m.get("step", 0) or 0)
        last_step = max(last_step, step)
        peak_army = max(peak_army, int(m.get("army") or 0))
        if step == 3000:
            eb3000 = m.get("enemy_bld")
            army3000 = m.get("army")
    print("%s last_step=%d army_peak=%d step3000 enemy_bld=%s army=%s"
          % (inst, last_step, peak_army, eb3000, army3000))
PYSUM
