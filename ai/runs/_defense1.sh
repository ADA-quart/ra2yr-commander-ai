#!/usr/bin/env bash
# defense1 (#272-277): anti-air priority in the base ring + a spread defend post.
#
# doctrine1 env5 (2026-10-24) lost 49 of 49 units in 200 decisions while the
# enemy unit count went 38 -> 40: three Kirov airships and three Crazy Ivans
# bombed a 49-unit blob standing on the one passable cell next to the yard.
# This batch makes the ring shoot up first, walks the army onto one of four
# rotating posts, and keeps an arctic control with both switches off.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=406943897aba300b8f0ad354eca653e3
ARMS="env1:arctic_circle:1:8000 env5:dry_heat:1:4000 env2:dry_heat:1:4000 env3:arctic_circle:0:4000"
CAP=${CAP:-10}
FAC=${FAC:-2}
cd "$AI" || exit 1

say() { echo "===== DEF $* $(date '+%H:%M:%S') ====="; }
say "PREFLIGHT"
"$PY" - <<'PYCOUNT' || { say "BUSY_GAMEMD abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("DEF_GAMEMD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for A in $ARMS; do
  INST=${A%%:*}
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    say "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { say "DLL_DRIFT $INST $m"; exit 1; }
done
say "preflight=OK miner_cap=$CAP factory_target=$FAC arms=4"

run_worker() {
  local INST=$1 MAP=$2 TREAT=$3 STEPS=$4
  local LOG=runs/defense_${INST}.out.log
  : > "$LOG"
  if [ "$TREAT" = "1" ]; then local AF=1 DP=600; else local AF=0 DP=0; fi
  echo "===== DEF ${INST} ${MAP} steps=${STEPS} air_first=${AF} defend_post=${DP} =====" >> "$LOG"
  RA2_MINER_CAP="$CAP" RA2_FACTORY_TARGET="$FAC" RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AIR_FIRST="$AF" RA2_DEFEND_POST_FRAMES="$DP" \
    RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=1 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty 0 --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/defense_${INST}.npz" >> "$LOG" 2>&1
  echo "===== DEF ${INST} exit=$? =====" >> "$LOG"
}

for A in $ARMS; do
  IFS=: read -r INST MAP TREAT STEPS <<< "$A"
  run_worker "$INST" "$MAP" "$TREAT" "$STEPS" &
done
wait
say "DONE"
for A in $ARMS; do
  IFS=: read -r INST MAP TREAT STEPS <<< "$A"
  echo "--- $INST ${MAP} treat=${TREAT} steps=${STEPS}"
  grep -a "DAGGER_TERMINAL" "runs/defense_${INST}.out.log" | tail -1
done
"$PY" - <<'PYSUM'
import re
print("--- #272-275 reads (step: bld army enemy enemy_bld atk_ok near/army)")
for inst in ("env1", "env5", "env2", "env3"):
    path = "runs/defense_%s.out.log" % inst
    try:
        text = open(path, errors="replace").read().splitlines()
    except OSError:
        continue
    rows = []
    wf = "?"
    atk = fired = 0
    for line in text:
        if line.startswith("DAGGER_DEF "):
            m = dict(re.findall(r"(\w+)=(\S+)", line))
            rows.append(m)
        elif line.startswith("DAGGER_PROD step=1500 "):
            wf = line.count("War Factory")
        elif line.startswith("DAGGER_ATK "):
            atk += 1
            fired += 0 if "cmds=0" in line else 1
    series = []
    for m in rows:
        s = int(m.get("step", 0) or 0)
        if s % 500 == 0 and s <= 3000:
            a = int(m.get("army") or 0)
            near = int(m.get("army_near") or 0)
            series.append("%d:b%s a%d e%s eb%s ok%s %.2f"
                          % (s, m.get("bld"), a, m.get("enemy"),
                             m.get("enemy_bld"), m.get("atk_ok"),
                             (near / a) if a else 0.0))
    print("%s wf@1500=%s atk=%d fired=%d" % (inst, wf, atk, fired))
    print("   " + " | ".join(series[-4:]))
PYSUM
