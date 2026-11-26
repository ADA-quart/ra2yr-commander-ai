#!/usr/bin/env bash
# power1 (#296-302): power economy + fighting under the AA umbrella.
#
# parallel1 env3 (2026-10-24) stood 4 Patriots and 3 Power Plants at step 1500
# and still measured -35 net power (600 of plants against 635 of load: three
# refineries, two war factories, two Airforce HQs, the lab, the four Patriots,
# the barracks and the depot).  Its army went 35 -> 18 -> 0 while three Kirovs
# flew over the base, and env2 -- +65 at the same step -- lost 34 -> 27 to the
# same air.  Every arm now keeps the balance >= RA2_POWER_RESERVE and clamps the
# local engage band to 16 cells once air is seen; env3/env5 set the reserve to
# -99999 so the plant rule never fires and the batch keeps a control.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:50 env3:arctic_circle:-99999 env2:dry_heat:50 env5:dry_heat:-99999"
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== PWR $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("PWR_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 RESERVE=$3
  local LOG=runs/pwr_${INST}.out.log
  : > "$LOG"
  echo "===== PWR ${INST} ${MAP} steps=${STEPS} reserve=${RESERVE} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=4 RA2_AA_MOBILE_TARGET=4 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE="$RESERVE" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/pwr_${INST}.npz" >> "$LOG" 2>&1
  echo "===== PWR ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP RESERVE <<< "$A"
  run_worker "$INST" "$MAP" "$RESERVE" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP RESERVE <<< "$A"
  echo "--- $INST ${MAP} reserve=${RESERVE}"
  grep -a "DAGGER_TERMINAL" "runs/pwr_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #296-300 reads")
for inst in ("env1", "env3", "env2", "env5"):
    try:
        text = open("runs/pwr_%s.out.log" % inst, errors="replace").read().splitlines()
    except OSError:
        continue
    peak = 0
    pwr = []
    neg_bld_patriot = []
    kirov_first = "-"
    kirov_peak = 0
    kirov_zero = "-"
    army_at_kirov = "-"
    army_300_later = "-"
    defs = {}
    for line in text:
        if line.startswith("DAGGER_DEF "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            step = int(m.get("step", 0) or 0)
            army = int(m.get("army") or 0)
            peak = max(peak, army)
            defs[step] = army
            foe = m.get("foe", "")
            k = re.search(r"kirov_airship:(\d+)", foe)
            count = int(k.group(1)) if k else 0
            if count:
                if kirov_first == "-":
                    kirov_first = step
                    army_at_kirov = army
                kirov_peak = max(kirov_peak, count)
            elif kirov_first != "-" and kirov_zero == "-":
                kirov_zero = step
        elif line.startswith("DAGGER_PROD "):
            step = int(re.search(r"step=(\d+)", line).group(1))
            p = re.search(r"pwr=(-?\d+)", line)
            if p:
                pwr.append((step, int(p.group(1))))
            if p and int(p.group(1)) < 0:
                bld = re.findall(r"'([^']*)'", line)
                neg_bld_patriot.append(sum("Patriot" in b for b in bld))
    if kirov_first != "-" and kirov_first != 0:
        later = [v for k, v in defs.items() if k >= kirov_first + 300]
        army_300_later = later[0] if later else "-"
    neg = sum(1 for _s, v in pwr if v < 0)
    print("%s pwr_min=%s pwr_neg=%d/%d kirov_first=%s peak=%s zero=%s "
          "army@kirov=%s army@+300=%s army_peak=%d patriot_when_neg=%s"
          % (inst,
             min((v for _s, v in pwr), default="-"), neg, len(pwr),
             kirov_first, kirov_peak, kirov_zero, army_at_kirov,
             army_300_later, peak, neg_bld_patriot[:6]))
PYSUM
