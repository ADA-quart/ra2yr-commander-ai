#!/usr/bin/env bash
# A2 baseline: the current best bot at the LAN default economy (Credits=10000,
# engine gives the built-in AI 5x = 50000), one arm per instance.
# Usage: _round_a2.sh <ai_difficulty> <steps> <run_tag>
set -uo pipefail
DIFF=${1:-0}
STEPS=${2:-2400}
RUN=${3:-a2d${DIFF}}
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
MAP=arctic_circle
INSTS=(env1 env2 env5 env7)
cd "$AI" || exit 1

if tasklist 2>/dev/null | grep -qi "gamemd"; then
  echo "RESIDUAL_PROCESS"; exit 1
fi
for INST in "${INSTS[@]}"; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

restore() {
  for INST in "${INSTS[@]}"; do
    if [ -f "instances/$INST/spawn.ini.a2_bak" ]; then
      mv -f "instances/$INST/spawn.ini.a2_bak" "instances/$INST/spawn.ini"
    fi
  done
}
trap restore EXIT

for INST in "${INSTS[@]}"; do
  cp "instances/$INST/spawn.ini" "instances/$INST/spawn.ini.a2_bak"
done
"$PY" - <<'PYEOF'
for inst in ("env1", "env2", "env5", "env7"):
    p = "instances/%s/spawn.ini" % inst
    d = open(p, "rb").read()
    d2 = d.replace(b"Credits=20000", b"Credits=10000", 1)
    if d2 == d:
        raise SystemExit("CREDITS_PATCH_FAILED " + inst)
    open(p, "wb").write(d2)
print("CREDITS 10000", flush=True)
PYEOF

for INST in "${INSTS[@]}"; do
  LOG="runs/${RUN}_${INST}.out.log"
  : > "$LOG"
  echo "===== A2 ${INST} diff=${DIFF} credits=10000 steps=${STEPS} $(date '+%H:%M:%S') =====" >> "$LOG"
  env \
  HSJJ_SIEGE=1 \
  RA2_MINER_CAP=10 RA2_FACTORY_TARGET=2 RA2_REF_FOLLOWS_MINERS=0 \
  RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 RA2_FIELD_HOLD=150 \
  RA2_AA_TARGET=0 RA2_AA_TARGET_AIR=1 RA2_AA_MOBILE_TARGET=6 \
  RA2_AA_POWER_FLOOR=100 RA2_AA_FILTER=1 RA2_FACTORY_DYNAMIC=1 \
  RA2_ATTACK_FLOOR=1.4 RA2_STRIKE_HOLD_FRAMES=900 \
  RA2_WITHDRAW_OUTMATCHED=1 \
  RA2_UNREACHABLE_SAMPLES=12 RA2_POCKET_LEGACY=0 \
  RA2_AIR_THREAT_CELLS=30 \
  RA2_QUEUE_PARALLEL=1 RA2_POWER_RESERVE=50 RA2_DEF_TABLE=1 \
  RA2_PRISM_GEO=1 RA2_PRISM_TARGET=3 \
  RA2_DEPLOY_POSTURE=1 RA2_DEPLOY_MAX_HOLD=200 \
  RA2_REWARD_BUILD_BONUS=0 RA2_PLACE_DEBUG=0 \
  RA2_GUARD_SPREAD=1 RA2_REPAIR_HP=0.85 RA2_REPAIR_MIN_MONEY=500 \
    "$PY" -u env/dagger_commander.py \
    --instance "$INST" --map "$MAP" --exec teacher \
    --steps "$STEPS" --sample-every 8 --units 8 --ai-players 1 \
    --ai-difficulty "$DIFF" --handicap 0 \
    --scenario none --frame-skip 10 \
    --out "runs/${RUN}_${INST}.npz" >> "$LOG" 2>&1 &
done
wait

echo "===== A2 diff=${DIFF} results ====="
for INST in "${INSTS[@]}"; do
  echo "--- ${INST} ---"
  grep -h "DAGGER_TERMINAL" "runs/${RUN}_${INST}.out.log" | tail -1
  grep -h "DAGGER_STATE" "runs/${RUN}_${INST}.out.log" | tail -1
done
echo "A2_DONE diff=${DIFF}"
