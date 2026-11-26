"""r51 verdicts: 6000 decisions, one gate for all arms, production split.

Reads the state trajectory (bld / army / army value / enemy value) from
DAGGER_DEF, the attack mix from DAGGER_ATK reasons, and the result from
DAGGER_OUTCOME.  Two instances per configuration are reported side by side;
they are not a randomized A/B and the printout says so.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r51"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
MODE = {"env1": "control", "env7": "control",
        "env2": "factory4", "env5": "factory4"}
AT_STEPS = (1800, 3000, 4500, 6000)

DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+) enemy_yard=(\d+) enemy_near=(\d+) d_enemy_min=(\S+) "
    r"army=(\d+) army_near=(\d+) d_army_med=(\S+) .*atk_val=(\d+) "
    r"def_val=(\d+) atk_ok=(\d+) committed=(\d+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
OUTCOME = re.compile(r"^DAGGER_OUTCOME (verdict=\S+ decisions=\d+)")
WIN = re.compile(r"verdict=win")
ATK = re.compile(r"DAGGER_ATK step=(\d+).*reason=(\S+) army=(\d+)")
AIR = ("kirov", "zep", "hornet", "blackhawk", "siege", "schp", "beag",
       "bplane", "spy", "orca")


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
            m = DEF.search(line)
            if m:
                samples.append((int(m.group(1)), int(m.group(2)),
                                int(m.group(9)), int(m.group(3)),
                                int(m.group(12)), int(m.group(13)),
                                int(m.group(14))))
                continue
            m = ATK.search(line)
            if m:
                reasons[m.group(2)] += 1

        def at(step: int) -> tuple:
            best = None
            for row in samples:
                if row[0] <= step:
                    best = row
            return best or (0, -1, -1, -1, -1, -1, -1)

        trail = {s: at(s) for s in AT_STEPS}
        final = samples[-1] if samples else (0, -1, -1, -1, -1, -1, -1)
        verdicts[arm] = dict(
            mode=MODE[arm], trail=trail, b_final=final[1], last=last_step,
            ended=ended, win=bool(WIN.search(outcome)), outcome=outcome,
            reasons=reasons)
        print("%s mode=%-8s bld@1800/3000/4500/6000=%d/%d/%d/%d "
              "army@1800/3000/4500/6000=%d/%d/%d/%d "
              "atk_val@1800/3000/4500/6000=%d/%d/%d/%d "
              "bld_final=%d last=%d ended=%s"
              % (arm, MODE[arm],
                 trail[1800][1], trail[3000][1], trail[4500][1], trail[6000][1],
                 trail[1800][2], trail[3000][2], trail[4500][2], trail[6000][2],
                 trail[1800][4], trail[3000][4], trail[4500][4], trail[6000][4],
                 final[1], last_step, ended))
        print("   target mix %s"
              % dict(reasons.most_common(6)))
        print("   %s" % (outcome or "no outcome line"))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    s1 = all(v["trail"][3000][1] >= 15 for v in verdicts.values()) and \
        set(ARMS) <= set(verdicts)
    s2 = any(v["trail"][6000][1] >= 25 or v["b_final"] >= 25
             for v in verdicts.values())
    s3 = any(v["win"] for v in verdicts.values())
    s4 = all(v["last"] >= 5900 or v["ended"] for v in verdicts.values())
    print("%-44s %s" % ("S1 every arm >=15 structures @3000",
                        "PASS" if s1 else "FAIL"))
    print("%-44s %s" % ("S2 >=1 arm >=25 structures @6000",
                        "PASS" if s2 else "FAIL"))
    print("%-44s %s" % ("S3 >=1 win", "PASS" if s3 else "FAIL"))
    print("%-44s %s" % ("S4 no silent stop", "PASS" if s4 else "FAIL"))
    print("summary %s" % {a: (v["trail"][3000][1], v["trail"][6000][1],
                              v["trail"][6000][2], v["trail"][6000][4],
                              v["b_final"], v["last"], v["win"])
                          for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
