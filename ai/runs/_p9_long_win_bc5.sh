#!/usr/bin/env bash
# P9: the win bar, and the control that decides whether a 0 is the learner's fault.
#
# Protocol: env127, --steps 6000 --units 8 --ai-players 1 --ai-difficulty 0
# --handicap 0 --scenario none, one game per (policy, game seed).  This is the
# goal's first acceptance item ("stable wins vs AIDifficulty=0 in 6000+
# decision games"), not a diagnostic crop: 1500 decisions (P7/P8) cannot
# produce a win because nothing has time to reach the enemy base.
#
# Bars, written before any of this batch exists:
#   T_can_win   teacher wins >= 1 of 3 games.  NOT a learner bar.  If the rule
#               teacher itself cannot win inside 6000 decisions, then a 0-win
#               prior is not evidence about the prior -- the demonstrated
#               doctrine has no winning trajectory to imitate, and this batch
#               reports a ROUTE GAP instead of a learner verdict.  That case
#               exits 2 and forbids the sentence "BC cannot win".
#   L1_stable   prior wins >= 2 of 3 games vs AIDifficulty=0.  This is the
#               operational reading of "stable wins"; it is only judged when
#               T_can_win passes.  0-2 of 3 is a fail, no rounding up.
#   L2_clean    per prior arm: rc==0, no OPENING_TIMEOUT, teacher_invalid=0,
#               no Traceback.  As in P8 this voids the measurement rather than
#               judging the policy; one re-run allowed, a second failure stops.
#   Context only, no bar: decisions survived, money, units, buildings, modes.
#               A "win" must be outcome=win from the engine's terminal state --
#               timeout is not a win, and "enemy_hp low" is not a win.
#
# Difficulty 2 is NOT in this batch.  P10 (>=1 win vs AIDifficulty=2) may only
# be scheduled after L1_stable passes; running it now would mix two questions
# and produce a number that answers neither.
#
# Pairing, stated so it cannot be re-read as a fairer design later: prior
# training seed i plays game seed 123+i.  Three (policy, game) pairs, not a
# 3x3 cross -- 9 arms at ~964 s each is 2.4 h for a first look.  If L1 lands on
# exactly 2/3, the cross is the next measurement, not a re-judgement of this one.
#
# Timing: 6 arms x (~964 s game + ~60 s opening/teardown) ~= 110 min.  Serial by
# construction (the harness hardcodes instances/env127); every arm re-checks
# runs/_p9_armed, and the batch refuses to start while any gamemd is alive.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
ARMED="$AI/runs/_p9_armed"
CANON=406943897aba300b8f0ad354eca653e3
P8_VERDICT=${P8_VERDICT:-runs/p8_verdict.txt}
GAME_SEEDS=${GAME_SEEDS:-"123 124 125"}
TRAIN_SEEDS=${TRAIN_SEEDS:-"0 1 2"}
cd "$AI" || exit 1
COMMON="--steps 6000 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0 \
--scenario none"

say() { echo "===== P9 $* $(date '+%H:%M:%S') ====="; }

say "PREFLIGHT"
[ -f "$ARMED" ] || { say "DISARMED: touch $ARMED 才会起批"; exit 1; }
if ! grep -qa "P8_VERDICT bars=4 fail=0" "$P8_VERDICT" 2>/dev/null; then
  say "BLOCKED_P8: $P8_VERDICT 没有通过的 'P8_VERDICT bars=4 fail=0'"
  say "行为门没过就不测胜负：1500 决策里连等待/生产都没有的模型，6000 决策只会更贵"
  exit 1
fi
"$PY" - <<'PYCOUNT' || { say "BUSY_COLLECTOR abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("P9_GAMEDD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT
for S in $TRAIN_SEEDS; do
  [ -f "runs/bc5_prior_s${S}.pt" ] || { say "MISSING runs/bc5_prior_s${S}.pt"; exit 1; }
done
"$PY" runs/_instance_guard.py --instance env127 || { say "GUARD_BUSY abort"; exit 1; }
m=$(md5sum "instances/env127/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
[ "$m" = "$CANON" ] || { say "DLL_DRIFT $m"; exit 1; }
say "preflight=OK arms=6 eta=~110min"

run_arm() {
  local tag="$1" seed="$2"; shift 2
  if [ ! -f "$ARMED" ]; then echo "P9_DISARMED before $tag -- 停止"; return 9; fi
  "$PY" runs/_instance_guard.py --instance env127 \
    || { echo "P9_BUSY before $tag -- 停止"; return 9; }
  say "arm $tag seed=$seed"
  "$PY" env/eval_commander_v2_harness.py "$@" $COMMON --seed "$seed" \
    --report "runs/p9_${tag}.json" > "runs/p9_${tag}.log" 2>&1
  local rc=$?
  echo "arm $tag rc=$rc"
  grep -a "V2_HARNESS_RESULT\|V2_HARNESS_LEGAL_ATTR\|OPENING_TIMEOUT\|Traceback" \
    "runs/p9_${tag}.log" || echo "arm $tag: 无 RESULT 行"
  echo "$rc" > "runs/p9_${tag}.rc"
  return 0
}

# teacher reference first: it decides whether a learner 0 is attributable.
for GS in $GAME_SEEDS; do
  run_arm "t${GS}" "$GS" --policy teacher
  [ $? -ge 9 ] && exit 9
done
i=0
for S in $TRAIN_SEEDS; do
  GS=$(echo $GAME_SEEDS | cut -d' ' -f$((i + 1)))
  run_arm "s${S}_g${GS}" "$GS" --policy ckpt --model "runs/bc5_prior_s${S}.pt"
  [ $? -ge 9 ] && exit 9
  i=$((i + 1))
done

say "VERDICT"
"$PY" - $GAME_SEEDS -- $TRAIN_SEEDS <<'PYV' | tee runs/p9_verdict.txt
import ast
import re
import sys
from pathlib import Path

sep = sys.argv.index("--")
game_seeds = sys.argv[1:sep]
train_seeds = sys.argv[sep + 1:]


def read(tag):
    log = Path("runs/p9_%s.log" % tag)
    rc_path = Path("runs/p9_%s.rc" % tag)
    text = log.read_text(errors="replace") if log.exists() else ""
    res = next((l for l in text.splitlines() if l.startswith("V2_HARNESS_RESULT")), None)
    attr = next((l for l in text.splitlines() if l.startswith("V2_HARNESS_LEGAL_ATTR")), None)
    if res is None or attr is None:
        return None

    def d(line, key):
        m = re.search(r"%s=(\{[^{}]*\})" % key, line)
        return ast.literal_eval(m.group(1)) if m else {}

    def num(line, key):
        m = re.search(r"%s=(-?\d+)" % key, line)
        return int(m.group(1)) if m else None

    def word(line, key):
        m = re.search(r"%s=(\S+)" % key, line)
        return m.group(1) if m else None

    return {
        "tag": tag,
        "rc": int(rc_path.read_text().strip()) if rc_path.exists() else 1,
        "outcome": word(res, "outcome"),
        "decisions": num(attr, "decisions") or 0,
        "invalid": num(res, "teacher_invalid") or 0,
        "rejected": num(res, "rejected") or 0,
        "money": num(res, "money"),
        "units": num(res, "units"),
        "buildings": num(res, "buildings"),
        "modes": d(res, "modes"),
        "opening_timeout": "OPENING_TIMEOUT" in text,
        "traceback": "Traceback" in text,
    }


t_tags = ["t%s" % g for g in game_seeds]
l_tags = ["s%s_g%s" % (s, game_seeds[i]) for i, s in enumerate(train_seeds)]
arms = {t: read(t) for t in t_tags + l_tags}
for tag, a in arms.items():
    if a is None:
        print("P9_ARM tag=%s MISSING_LOG" % tag, flush=True)
        continue
    print("P9_ARM tag=%s outcome=%s decisions=%d money=%s units=%s bld=%s "
          "modes=%s rc=%d invalid=%d rejected=%d"
          % (tag, a["outcome"], a["decisions"], a["money"], a["units"],
             a["buildings"], a["modes"], a["rc"], a["invalid"], a["rejected"]),
          flush=True)

t_arms = [arms[t] for t in t_tags if arms[t]]
l_arms = [arms[t] for t in l_tags if arms[t]]
t_wins = [a["tag"] for a in t_arms if a["outcome"] == "win"]
l_wins = [a["tag"] for a in l_arms if a["outcome"] == "win"]
t_dirty = [a["tag"] for a in t_arms if a["rc"] or a["invalid"]
           or a["opening_timeout"] or a["traceback"]]
l_dirty = [a["tag"] for a in l_arms if a["rc"] or a["invalid"]
           or a["opening_timeout"] or a["traceback"]]

checks = []
failed = []


def bar(name, ok, detail):
    checks.append(name)
    if not ok:
        failed.append(name)
    print("P9_BAR %s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)


bar("T_can_win", len(t_wins) >= 1,
    "teacher wins=%d/%d %s (if 0: route gap, learner 0 is not attributable)"
    % (len(t_wins), len(t_arms), t_wins))
bar("L2_clean", not l_dirty,
    "prior dirty=%s" % (l_dirty or "none"))

teacher_ok = len(t_wins) >= 1
if not teacher_ok:
    print("P9_ROUTE_GAP teacher could not win in 6000 decisions: no demonstrated "
          "winning trajectory. Fix the teacher doctrine (massing / retreat / "
          "upgrades) and re-collect before judging BC.", flush=True)
    print("P9_VERDICT bars=%d fail=%d NOT_JUDGED (teacher control failed)"
          % (len(checks), len(failed)), flush=True)
    raise SystemExit(2)

bar("L1_stable", len(l_wins) >= 2,
    "prior wins=%d/%d %s >= 2 (AIDifficulty=0, 6000 decisions)"
    % (len(l_wins), len(l_arms), l_wins))
print("P9_NOTE AIDifficulty=2 (P10) is scheduled only after L1_stable passes.",
      flush=True)
ok = not failed
print("P9_VERDICT bars=%d fail=%d %s"
      % (len(checks), len(failed), "PASS" if ok else "FAIL"), flush=True)
if failed:
    print("P9_FAILED %s" % " ".join(failed), flush=True)
raise SystemExit(0 if ok else 1)
PYV
v=$?
[ $v -eq 0 ] && say "P9_PASS -> P10：AIDifficulty=2，>=1 胜 / 3 臂"
[ $v -eq 2 ] && say "P9_ROUTE_GAP -> 先修教师条令并重采，本轮不判 BC"
say "P9_DRIVER_DONE"
exit $v
