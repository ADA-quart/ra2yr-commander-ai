#!/usr/bin/env bash
# parallel1 (#289-295): feed both production lines, reactive AA, keep the
# opening army.
#
# aa1 env2 (2026-10-24) pressed 321 vehicle orders against 41 infantry over 2350
# decisions -- the War Factory was refilled whenever it drained while the
# Barracks sat idle -- and the standing army never passed 15 while the Computer
# went 28 -> 85 objects and 8 -> 39 structures.  pocket_min was 0 from step 450.
# That same match ordered attack-field on one conscript 26 cells out on decision
# 125 with the whole 14-unit opening army and had army=0 by decision 250.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:1 env3:arctic_circle:0 env2:dry_heat:1 env5:dry_heat:0"
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== PAR $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("PAR_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 PAR=${3:-1}
  local LOG=runs/par_${INST}.out.log
  : > "$LOG"
  echo "===== PAR ${INST} ${MAP} steps=${STEPS} queue_parallel=${PAR} aa=reactive =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=4 RA2_AA_MOBILE_TARGET=4 \
  RA2_QUEUE_PARALLEL="$PAR" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/par_${INST}.npz" >> "$LOG" 2>&1
  echo "===== PAR ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP PAR <<< "$A"
  run_worker "$INST" "$MAP" "$PAR" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP PAR <<< "$A"
  echo "--- $INST ${MAP} parallel=${PAR}"
  grep -a "DAGGER_TERMINAL" "runs/par_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #289-293 reads")
for inst, par in (("env1", 1), ("env3", 0), ("env2", 1), ("env5", 0)):
    try:
        text = open("runs/par_%s.out.log" % inst, errors="replace").read().splitlines()
    except OSError:
        continue
    peak = 0
    army300 = "-"
    guardian_peak = 0
    patriot_1500 = 0
    lab_first = "-"
    factory_peak = 0
    pocket0 = "-"
    for line in text:
        if line.startswith("DAGGER_DEF "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            step = int(m.get("step", 0) or 0)
            army = int(m.get("army") or 0)
            peak = max(peak, army)
            if step <= 300:
                army300 = army
            own = m.get("own", "-")
            g = re.search(r"guardian_gi:(\d+)", own)
            guardian_peak = max(guardian_peak, int(g.group(1)) if g else 0)
            if pocket0 == "-" and step >= 450:
                pocket0 = m.get("pocket_min", "?")
        elif line.startswith("DAGGER_PROD "):
            step = int(re.search(r"step=(\d+)", line).group(1))
            bld = re.findall(r"'([^']*)'", line)
            if step <= 1500:
                patriot_1500 = max(
                    patriot_1500, sum("Patriot" in b for b in bld))
            if lab_first == "-" and any("Battle Lab" in b for b in bld):
                lab_first = step
            factory_peak = max(
                factory_peak, sum("War Factory" in b for b in bld))
    print("%s parallel=%d army_peak=%d army@300=%s guardian_peak=%d "
          "patriot@1500=%d lab_first=%s war_factory_max=%d pocket@450+=%s"
          % (inst, par, peak, army300, guardian_peak, patriot_1500,
             lab_first, factory_peak, pocket0))
PYSUM
