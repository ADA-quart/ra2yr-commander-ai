#!/usr/bin/env bash
# aa1 (#282-288): the air-defense layer.
#
# doctrine1 env5 lost 49 of 49 units to three Kirov airships and killed none of
# them: the teacher's defense list holds only Pill Box and Sentry Gun, and an
# anti-air missile has no damage row against tank armour, so nothing in the
# purchase or build rules could ever select a Patriot, an IFV or a Guardian GI.
# rulesmd prices exactly that layer (NASAM 1000 / RedEye2 range 12, FV 600,
# GGI 400) and its own AI runs AARatio=.14, AALimit=10.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:1 env3:arctic_circle:0 env2:dry_heat:1 env5:dry_heat:1"
STEPS=${STEPS:-4000}
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== AA $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("AA_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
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
  local INST=$1 MAP=$2 AA=${3:-1}
  local LOG=runs/aa_${INST}.out.log
  : > "$LOG"
  if [ "$AA" = "1" ]; then local AT=2 ATA=4 ATM=4; else local AT=0 ATA=0 ATM=0; fi
  echo "===== AA ${INST} ${MAP} steps=${STEPS} aa_target=${AT} aa_air=${ATA} aa_mobile=${ATM} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET="$AT" RA2_AA_TARGET_AIR="$ATA" RA2_AA_MOBILE_TARGET="$ATM" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/aa_${INST}.npz" >> "$LOG" 2>&1
  echo "===== AA ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP AA <<< "$A"
  run_worker "$INST" "$MAP" "$AA" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP AA <<< "$A"
  echo "--- $INST ${MAP} aa=${AA}"
  grep -a "DAGGER_TERMINAL" "runs/aa_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #282-285 reads")
for inst in ("env1", "env3", "env2", "env5"):
    try:
        text = open("runs/aa_%s.out.log" % inst, errors="replace").read().splitlines()
    except OSError:
        continue
    peak, army_last = 0, "?"
    kirov = []
    bld_patriot = []
    for line in text:
        if line.startswith("DAGGER_DEF "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            step = int(m.get("step", 0) or 0)
            peak = max(peak, int(m.get("army") or 0))
            if step <= 1600:
                army_last = m.get("army")
            n = int(re.search(r"kirov_airship:(\d+)", line).group(1)) \
                if "kirov_airship:" in line else 0
            kirov.append((step, n))
        elif line.startswith("DAGGER_PROD "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            k = int(m.get("step", 0) or 0)
            if k <= 1500:
                bld_patriot.append((k, line.count("Allied Patriot Missile")))
    best = max((p for _, p in bld_patriot), default=0)
    last = bld_patriot[-1] if bld_patriot else ("-", 0)
    first = next(((s, n) for s, n in kirov if n), None)
    after = "-"
    if first is not None:
        window = [n for s, n in kirov if first[0] < s <= first[0] + 300]
        after = (first[1], min(window)) if window else first[1]
    print("%s army_peak=%d army@1600=%s patriot_max@1500=%d (at %s) kirov_first=%s kirov<=300=%s"
          % (inst, peak, army_last, best, last[0], first, after))
PYSUM
