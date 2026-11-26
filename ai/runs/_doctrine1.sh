#!/usr/bin/env bash
# doctrine1 (#266-271): build/fight time-slice + focus fire + ratio expansion.
#
# ref1 showed the enemy visible count never fell by ten in any arm while our
# army went 44 -> 3 (env1), and `atk_ok=1` appeared in 0/40 samples: the
# purchase rule (money >= 400, army < 60) is true almost every decision and
# sits above every attack rule, so building and buying ate the whole match.
# This batch changes three things at once on purpose -- time slice, focus
# latch, ratio-ordered expansion -- and keeps two control arms to read which
# of them did anything.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
# env3 last died at step 1525 (`deploy_mcv: RuntimeError` -> connect failed),
# so it sits on a control arm; doctrine conclusions rest on env1/env5.
ARMS="env1:arctic_circle:1 env5:dry_heat:1 env2:dry_heat:0 env3:arctic_circle:0"
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== DOC $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("DOC_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 DYN=$3
  local LOG=runs/doctrine_${INST}.out.log
  : > "$LOG"
  if [ "$DYN" = "1" ]; then
    local CP=2 EC=30 FH=150
  else
    local CP=0 EC=0 FH=0
  fi
  echo "===== DOC ${INST} ${MAP} steps=${STEPS} doctrine=${DYN} combat_period=${CP} engage_cells=${EC} field_hold=${FH} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD="$CP" RA2_ENGAGE_CELLS="$EC" RA2_FIELD_HOLD="$FH" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/doctrine_${INST}.npz" >> "$LOG" 2>&1
  echo "===== DOC ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP DYN <<< "$A"
  run_worker "$INST" "$MAP" "$DYN" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP DYN <<< "$A"
  echo "--- $INST ${MAP} doctrine=${DYN}"
  grep -a "DAGGER_TERMINAL" "runs/doctrine_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #266-268 mechanical reads")
for inst in ("env1", "env5", "env2", "env3"):
    path = "runs/doctrine_%s.out.log" % inst
    try:
        text = open(path, errors="replace").read().splitlines()
    except OSError:
        continue
    enemy_peak, drop, drop_step = 0, 0, -1
    army_peak, army_last = 0, 0
    wf = "?"
    atk = fired = 0
    for line in text:
        if line.startswith("DAGGER_DEF "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            step = int(m.get("step", 0) or 0)
            try:
                n = int(m.get("enemy", 0))
                a = int(m.get("army", 0))
            except ValueError:
                continue
            enemy_peak = max(enemy_peak, n)
            army_peak = max(army_peak, a)
            if step <= 2500:
                army_last = a
                if enemy_peak - n >= 10 and drop_step < 0:
                    drop, drop_step = enemy_peak - n, step
        elif line.startswith("DAGGER_PROD step=1500 "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            wf = line.count("War Factory")
        elif line.startswith("DAGGER_ATK "):
            atk += 1
            if "cmds=0" not in line:
                fired += 1
    print("%s enemy_peak=%d drop=%d@%d army_peak=%d army@2500=%d wf@1500=%s atk=%d fired=%d"
          % (inst, enemy_peak, drop, drop_step, army_peak, army_last, wf, atk, fired))
PYSUM
