#!/usr/bin/env bash
# Probe: what starting money does the built-in AI get at AIDifficulty 0 vs 2,
# and does it scale with Credits?  Measurement only, 3 short games.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
CANON=b924692617bce07c1c3d95958a1c0aef
cd "$AI" || exit 1

if tasklist 2>/dev/null | grep -qi "gamemd"; then
  echo "RESIDUAL_PROCESS"; exit 1
fi
for INST in env1 env2 env5; do
  "$PY" runs/_instance_guard.py --instance "$INST" --clean || {
    echo "GUARD_BUSY $INST"; exit 1; }
  m=$(md5sum "instances/$INST/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
  [ "$m" = "$CANON" ] || { echo "DLL_DRIFT $INST $m"; exit 1; }
done

restore() {
  for INST in env1 env2 env5; do
    if [ -f "instances/$INST/spawn.ini.probe_bak" ]; then
      mv -f "instances/$INST/spawn.ini.probe_bak" "instances/$INST/spawn.ini"
    fi
  done
}
trap restore EXIT

for INST in env1 env2 env5; do
  cp "instances/$INST/spawn.ini" "instances/$INST/spawn.ini.probe_bak"
done

"$PY" - <<'PYEOF'
pairs = (("env1", "10000"), ("env2", "10000"), ("env5", "20000"))
for inst, cred in pairs:
    p = "instances/%s/spawn.ini" % inst
    d = open(p, "rb").read()
    d2 = d.replace(b"Credits=20000", b"Credits=" + cred.encode(), 1)
    if d2 == d and cred != "20000":
        raise SystemExit("CREDITS_PATCH_FAILED " + inst)
    open(p, "wb").write(d2)
    print("CREDITS", inst, cred, flush=True)
PYEOF

: > runs/_probe_env1.jsonl
: > runs/_probe_env2.jsonl
: > runs/_probe_env5.jsonl

"$PY" -u runs/_probe_houses.py --port 14522 --out runs/_probe_env1.jsonl \
  > runs/_probe_env1.reader.log 2>&1 &
"$PY" -u runs/_probe_houses.py --port 14523 --out runs/_probe_env2.jsonl \
  > runs/_probe_env2.reader.log 2>&1 &
"$PY" -u runs/_probe_houses.py --port 14526 --out runs/_probe_env5.jsonl \
  > runs/_probe_env5.reader.log 2>&1 &

env RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 \
  "$PY" -u env/dagger_commander.py --instance env1 --map arctic_circle \
  --exec teacher --steps 8 --units 8 --ai-players 1 --ai-difficulty 0 \
  --handicap 0 --scenario none --frame-skip 10 --opening-timeout 40 \
  --out runs/_probe_env1.npz > runs/_probe_env1.out 2>&1 &
env RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 \
  "$PY" -u env/dagger_commander.py --instance env2 --map arctic_circle \
  --exec teacher --steps 8 --units 8 --ai-players 1 --ai-difficulty 2 \
  --handicap 0 --scenario none --frame-skip 10 --opening-timeout 40 \
  --out runs/_probe_env2.npz > runs/_probe_env2.out 2>&1 &
env RA2_COMBAT_PERIOD=2 RA2_ENGAGE_CELLS=30 \
  "$PY" -u env/dagger_commander.py --instance env5 --map arctic_circle \
  --exec teacher --steps 8 --units 8 --ai-players 1 --ai-difficulty 0 \
  --handicap 0 --scenario none --frame-skip 10 --opening-timeout 40 \
  --out runs/_probe_env5.npz > runs/_probe_env5.out 2>&1 &

sleep 12
powershell -NoProfile -ExecutionPolicy Bypass -File "$AI/hide_game_windows.ps1" \
  >> runs/_probe_hide.log 2>&1

wait

echo "===== probe results ====="
for INST in env1 env2 env5; do
  echo "--- $INST ---"
  head -2 "runs/_probe_${INST}.jsonl"
  tail -3 "runs/_probe_${INST}.out"
done
