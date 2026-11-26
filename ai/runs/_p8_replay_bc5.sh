#!/usr/bin/env bash
# P8: native replay of the bc5 prior -- does fixing the LABELS change behaviour?
#
# These bars are written before the data exists (same rule as the corpus gates:
# no threshold may be tuned after the numbers land, and a miss is reported as a
# miss).  P7 is the reference because it is the identical protocol on the
# identical instance, measured with the counters this script now reads:
#
#   arm P (commander_p5.pt): loss at step 1432, NOOP 0/1433 chosen,
#     PRODUCE chosen 20 out of 1233 legal steps = 1.6%, money 19175 unspent.
#   arm T (rule teacher):    timeout, alive 1500, NOOP 631 = 42%,
#     PRODUCE 257/581 = 44.2%, units 29 buildings 13.
#
# So bc3's prior learned "every decision must press a button" and could not
# spend, and both defects were traced to the recorder, not the network: NOOP
# labels were filtered as dead buttons (#100) and PRODUCE was under-predicted
# because the observation carried no cost/queue information (#88, judged FAIL --
# the card is NOT the explanation this round).  bc5 is the first corpus where
# the NOOP rows exist.  P8 is therefore the first *behavioural* test of the
# four recorder fixes, and the payoff test for #100 specifically.
#
# What is measured (read the counters, not the win rate):
#   N1 NOOP learned:   mean over the 3 prior arms of modes['NOOP']/decisions
#                      >= 0.10   (P5 = 0.000, teacher = 0.42; 0.10 is a third
#                      of the way, deliberately modest -- the bar is "waiting
#                      exists at all", not "waiting matches the teacher").
#                      NOTE: `waiting=` in the log is NOT the NOOP count; P7
#                      printed waiting=113 on both arms.  Read modes['NOOP'].
#   N2 PRODUCE spent:  mean of chosen_when_produce_legal['PRODUCE'] /
#                      produce_legal >= 0.10 (P5 = 0.016, teacher = 0.442).
#   N3 survives:       at least 2 of 3 arms reach outcome=timeout at the full
#                      1500-decision budget (P5 died at 1432).  Two of three,
#                      not three: the engine is only near-reproducible
#                      (~1.5e-4 same seed), so one arm flipping between living
#                      and dying is noise, two flipping is a property.
#   N4 clean run:      per arm rc==0, no OPENING_TIMEOUT, teacher_invalid=0,
#                      no Traceback.  N4 is not a policy bar -- it voids the
#                      measurement.  One re-run per arm is allowed; a second
#                      N4 failure stops the batch and gets reported instead of
#                      being quietly retried until it passes.
#
# NOT measured here, and not to be claimed from here: winning.  1500 decisions
# is the P7 comparison length, not a game.  The win bars are the goal's own
# acceptance criteria and belong to P9 (6000+ decisions vs AIDifficulty=0, then
# >=1 win vs AIDifficulty=2).  P8 passing buys the *permission* to run P9.
#
# Serial by construction: the harness hardcodes instances/env127, and every arm
# re-checks runs/_p8_armed before launching (TaskStop kills the child, not the
# driver bash -- that overlap has already destroyed one P7 reading).  The
# collector batch must be finished first: it owns four gamemd processes and a
# loaded CPU, and the opening path is the first thing to time out under that
# load -- an OPENING_TIMEOUT here would be a false N4.
set -uo pipefail
AI=/c/Projects/hsjj/ai
PY=/c/Users/Alpha/.conda/envs/ra2ai/python.exe
ARMED="$AI/runs/_p8_armed"
CANON=406943897aba300b8f0ad354eca653e3
PRIOR_LOG=${PRIOR_LOG:-runs/_train_bc5_prior.out.log}
SEEDS=${SEEDS:-"0 1 2"}
cd "$AI" || exit 1
# P7 protocol, verbatim. Changing any of these makes N1-N3 incomparable.
COMMON="--steps 1500 --units 8 --ai-players 1 --ai-difficulty 0 --handicap 0 \
--scenario none --seed 123"

say() { echo "===== P8 $* $(date '+%H:%M:%S') ====="; }

say "PREFLIGHT"
[ -f "$ARMED" ] || { say "DISARMED: touch $ARMED 才会起批"; exit 1; }

# gate 0: the offline prior must have passed its own pre-registered bars O1-O4.
if ! grep -qa "BC4_PRIOR_VERDICT bars=4 fail=0" "$PRIOR_LOG" 2>/dev/null; then
  say "BLOCKED_PRIOR: $PRIOR_LOG 没有 'BC4_PRIOR_VERDICT bars=4 fail=0'"
  say "离线判据没过就不起原生局：省 4x5 分钟机器时间，也不给事后找补的机会"
  exit 1
fi

# gate 1: nothing else may be driving a game (collectors included).
"$PY" - <<'PYCOUNT' || { say "BUSY_COLLECTOR abort"; exit 1; }
import sys, psutil
n = [p for p in psutil.process_iter(["name", "cmdline"])
     if (p.info["name"] or "").lower() == "gamemd-spawn-ra2yrcpp.exe"]
print("P8_GAMEDD alive=%d %s" % (len(n), [p.pid for p in n][:8]), flush=True)
sys.exit(0 if not n else 1)
PYCOUNT

for S in $SEEDS; do
  M="runs/bc5_prior_s${S}.pt"
  [ -f "$M" ] || { say "MISSING $M"; exit 1; }
done
md5sum env/eval_commander_v2_harness.py | cut -d' ' -f1 | sed 's/^/P8_HARNESS_MD5 /'
"$PY" runs/_instance_guard.py --instance env127 || { say "GUARD_BUSY abort"; exit 1; }
m=$(md5sum "instances/env127/libra2yrcpp.dll" 2>/dev/null | cut -d' ' -f1)
[ "$m" = "$CANON" ] || { say "DLL_DRIFT $m"; exit 1; }
say "preflight=OK"

run_arm() {
  local tag="$1"; shift
  if [ ! -f "$ARMED" ]; then echo "P8_DISARMED before $tag -- 停止"; return 9; fi
  "$PY" runs/_instance_guard.py --instance env127 \
    || { echo "P8_BUSY before $tag -- 停止"; return 9; }
  say "arm $tag"
  "$PY" env/eval_commander_v2_harness.py "$@" $COMMON \
    --report "runs/p8_${tag}.json" > "runs/p8_${tag}.log" 2>&1
  local rc=$?
  echo "arm $tag rc=$rc"
  grep -a "V2_HARNESS_RESULT\|V2_HARNESS_LEGAL_ATTR\|OPENING_TIMEOUT\|Traceback" \
    "runs/p8_${tag}.log" || echo "arm $tag: 无 RESULT 行"
  echo "$rc" > "runs/p8_${tag}.rc"
  return 0
}

# teacher arm first: it re-measures the reference denominator in this exact
# build, so N2's comparison cannot be accused of quoting a stale log.
run_arm teacher --policy teacher
[ $? -ge 9 ] && exit 9
for S in $SEEDS; do
  run_arm "s${S}" --policy ckpt --model "runs/bc5_prior_s${S}.pt"
  [ $? -ge 9 ] && exit 9
done

say "VERDICT"
"$PY" - ${SEEDS} <<'PYV' | tee runs/p8_verdict.txt
import ast
import re
import sys
from pathlib import Path

seeds = sys.argv[1:]


def read(tag):
    log = Path("runs/p8_%s.log" % tag)
    rc_path = Path("runs/p8_%s.rc" % tag)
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
    decisions = num(attr, "decisions") or 0
    produce_legal = num(attr, "produce_legal") or 0
    modes = d(res, "modes")
    when = d(attr, "chosen_when_produce_legal")
    return {
        "tag": tag,
        "rc": int(rc_path.read_text().strip()) if rc_path.exists() else 1,
        "decisions": decisions,
        "noop": modes.get("NOOP", 0),
        "noop_share": modes.get("NOOP", 0) / max(1, decisions),
        "produce": when.get("PRODUCE", modes.get("PRODUCE", 0)),
        "produce_legal": produce_legal,
        "produce_rate": when.get("PRODUCE", 0) / max(1, produce_legal),
        "outcome": word(res, "outcome"),
        "invalid": num(res, "teacher_invalid") or 0,
        "rejected": num(res, "rejected") or 0,
        "money": num(res, "money"),
        "units": num(res, "units"),
        "buildings": num(res, "buildings"),
        "opening_timeout": "OPENING_TIMEOUT" in text,
        "traceback": "Traceback" in text,
    }


arms = {t: read(t) for t in ["teacher"] + ["s%s" % s for s in seeds]}
for tag, a in arms.items():
    if a is None:
        print("P8_ARM tag=%s MISSING_LOG" % tag, flush=True)
        continue
    print("P8_ARM tag=%s outcome=%s decisions=%d noop=%d(%.3f) produce=%d/%d(%.3f) "
          "rc=%d teacher_invalid=%d rejected=%d money=%s units=%s bld=%s"
          % (tag, a["outcome"], a["decisions"], a["noop"], a["noop_share"],
             a["produce"], a["produce_legal"], a["produce_rate"], a["rc"],
             a["invalid"], a["rejected"], a["money"], a["units"], a["buildings"]),
          flush=True)

pri = [a for a in ("s%s" % s for s in seeds) if arms[a]]
if not pri:
    print("P8_VERDICT fail=1 note=no prior arms measured", flush=True)
    raise SystemExit(1)
mean = lambda vals: sum(vals) / len(vals) if vals else 0.0
spread = lambda vals: (max(vals) - min(vals)) if len(vals) > 1 else 0.0

noop_mean = mean([arms[t]["noop_share"] for t in pri])
prod_mean = mean([arms[t]["produce_rate"] for t in pri])
alive = [t for t in pri if arms[t]["outcome"] == "timeout"]
dirty = [t for t in pri if arms[t]["rc"] or arms[t]["invalid"] or
         arms[t]["opening_timeout"] or arms[t]["traceback"]]

ref = arms.get("teacher")
if ref:
    print("P8_REF teacher noop=%.3f produce=%d/%d=%.3f outcome=%s"
          % (ref["noop_share"], ref["produce"], ref["produce_legal"],
             ref["produce_rate"], ref["outcome"]), flush=True)
print("P8_INFO prior arms=%d noop_spread=%.3f produce_spread=%.3f alive=%s"
      % (len(pri), spread([arms[t]["noop_share"] for t in pri]),
         spread([arms[t]["produce_rate"] for t in pri]), alive), flush=True)

checks = []
failed = []
def bar(name, ok, detail):
    checks.append(name)
    if not ok:
        failed.append(name)
    print("P8_BAR %s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)

bar("N1_noop_learned", noop_mean >= 0.10,
    "mean=%.3f >= 0.10 (P5=0.000 teacher=%s)"
    % (noop_mean, "%.3f" % ref["noop_share"] if ref else "n/a"))
bar("N2_produce_spent", prod_mean >= 0.10,
    "mean=%.3f >= 0.10 (P5=0.016 teacher=%s)"
    % (prod_mean, "%.3f" % ref["produce_rate"] if ref else "n/a"))
bar("N3_survives_budget", len(alive) >= 2,
    "alive=%d/%d >= 2 (P5 died at 1432)" % (len(alive), len(pri)))
bar("N4_clean_run", not dirty,
    "dirty=%s (voids the measurement, not the policy)" % (dirty or "none"))

print("P8_NOTE this batch does not measure winning; win bars are P9", flush=True)
incomplete = 4 - len(checks)
ok = not failed and not incomplete
print("P8_VERDICT bars=%d fail=%d %s%s"
      % (len(checks), len(failed) + incomplete,
         "PASS" if ok else "FAIL",
         " note=%d bars unparsed" % incomplete if incomplete else ""), flush=True)
if failed:
    print("P8_FAILED %s" % " ".join(failed), flush=True)
raise SystemExit(0 if ok else 1)
PYV
v=$?
[ $v -eq 0 ] && say "P8_PASS -> 下一批 P9：6000 决策 vs AIDifficulty=0（胜负判据在这里）"
say "P8_DRIVER_DONE"
exit $v
