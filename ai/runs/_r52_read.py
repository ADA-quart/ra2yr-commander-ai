"""r52 verdicts: does the withdraw branch keep the army?

The mechanic is read from DAGGER_STEP reason= (every 50 decisions), the state
from DAGGER_DEF, the result from DAGGER_OUTCOME.  Baseline is each arm's own
r51 run, so the comparison survives the map difference between instances.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r52"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
WD = {"env1", "env5"}
AT_STEPS = (1800, 2200, 2600, 3000)
# r51: army@2600, bld@3000, last decision
BASE = {"env1": (10, 2, 2980), "env2": (23, 4, 3604),
        "env5": (8, 3, 2813), "env7": (1, 3, 2699)}

DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+) enemy_yard=(\d+) enemy_near=(\d+) d_enemy_min=(\S+) "
    r"army=(\d+) army_near=(\d+) d_army_med=(\S+) .*atk_val=(\d+)")
STEPLINE = re.compile(r"^DAGGER_STEP step=(\d+) .*reason=(\S+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
OUTCOME = re.compile(r"^DAGGER_OUTCOME (verdict=\S+ decisions=\d+)")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        samples: list[tuple] = []
        reasons: Counter = Counter()
        last_step = 0
        ended = False
        outcome = ""
        for line in log.read_text(errors="replace").splitlines():
            m = STEP.search(line)
            if m:
                last_step = max(last_step, int(m.group(1)))
            if END.match(line):
                ended = True
            m = OUTCOME.match(line)
            if m:
                outcome = m.group(1)
            m = STEPLINE.match(line)
            if m:
                reasons[m.group(2)] += 1
                continue
            m = DEF.search(line)
            if m:
                samples.append((int(m.group(1)), int(m.group(2)),
                                int(m.group(9)), int(m.group(12))))
                continue

        def at(step: int) -> tuple:
            best = None
            for row in samples:
                if row[0] <= step:
                    best = row
            return best or (0, -1, -1, -1)

        trail = {s: at(s) for s in AT_STEPS}
        final = samples[-1] if samples else (0, -1, -1, -1)
        wd = reasons.get("withdraw-outmatched", 0)
        verdicts[arm] = dict(
            wd=arm in WD, b2600=trail[2600][1], a2600=trail[2600][2],
            b3000=trail[3000][1], b_final=final[1], last=last_step,
            ended=ended, wd_n=wd, reasons=reasons, outcome=outcome)
        print("%s %-9s bld@1800/2200/2600/3000=%d/%d/%d/%d "
              "army@1800/2200/2600/3000=%d/%d/%d/%d bld_final=%d "
              "last=%d ended=%s withdraw=%d"
              % (arm, "withdraw" if arm in WD else "control",
                 trail[1800][1], trail[2200][1], trail[2600][1], trail[3000][1],
                 trail[1800][2], trail[2200][2], trail[2600][2], trail[3000][2],
                 final[1], last_step, ended, wd))
        print("   r51: army@2600=%d bld@3000=%d last=%d" % BASE[arm])
        print("   top reasons %s" % dict(reasons.most_common(6)))
        print("   %s" % (outcome or "no outcome line"))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    u1 = any(v["wd_n"] > 0 for v in verdicts.values() if v["wd"])
    u2 = all(verdicts[a]["a2600"] >= 15 for a in WD if a in verdicts) and \
        WD <= set(verdicts)
    u3 = all(verdicts[a]["b3000"] >= BASE[a][1] for a in WD
             if a in verdicts) and WD <= set(verdicts)
    u4 = any(v["last"] >= 4000 or (v["ended"] and v["last"] >= 4000)
             for v in verdicts.values())
    u5 = all(v["last"] >= 5900 or v["ended"] for v in verdicts.values())
    print("%-44s %s" % ("U1 withdraw-outmatched logged", "PASS" if u1 else "FAIL"))
    print("%-44s %s" % ("U2 withdraw arms >=15 mobile @2600",
                        "PASS" if u2 else "FAIL"))
    print("%-44s %s" % ("U3 withdraw arms bld@3000 >= r51",
                        "PASS" if u3 else "FAIL"))
    print("%-44s %s" % ("U4 >=1 arm alive at 4000", "PASS" if u4 else "FAIL"))
    print("%-44s %s" % ("U5 no silent stop", "PASS" if u5 else "FAIL"))
    print("summary %s" % {a: (v["b2600"], v["a2600"], v["b3000"],
                              v["b_final"], v["last"], v["wd_n"])
                          for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
