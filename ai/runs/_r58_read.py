"""r58 verdicts: does the field-with-structure-obstacles move the army out?

r56/r57 wrote the attack-move destination onto 40 units but named a cell six cells
away, because the distance field's shortest route ran through our own base.
This reader separates "a press was issued" from "the press moved the army":
M1 reads the logged ground distance series, M2 the median unit's distance from
home.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r58"
ARMS = sys.argv[2:] or ["env1", "env7"]

ATK = re.compile(r"DAGGER_ATK step=(\d+) .*?hp=(\d+) bld=(\d+) "
                 r"tname=(\S+)")
PATH = re.compile(r"-p(\d+)")
DEF = re.compile(r"DAGGER_DEF step=(\d+) .*?d_army_med=([0-9.]+)")
OUT = re.compile(r"DAGGER_OUTCOME verdict=(\S+) decisions=(\d+)")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        route: list[int] = []
        hp: list[int] = []
        army_d: list[float] = []
        outcome = "-"
        decisions = 0
        for line in log.read_text(errors="replace").splitlines():
            m = OUT.search(line)
            if m:
                outcome = m.group(1)
                decisions = int(m.group(2))
                continue
            m = DEF.search(line)
            if m:
                army_d.append(float(m.group(2)))
                continue
            m = ATK.search(line)
            if not m or int(m.group(3)) != 1 or \
                    "construction_yard" not in m.group(4):
                continue
            hp.append(int(m.group(2)))
            p = PATH.search(line)
            if p:
                route.append(int(p.group(1)))
        drop = (route[0] - min(route)) if route else 0
        v = dict(route_first=route[0] if route else -1,
                 route_best=min(route) if route else -1,
                 route_drop=drop,
                 army_med_max=max(army_d) if army_d else -1,
                 yard_low=min(hp) if hp else -1,
                 presses=len(hp), outcome=outcome, decisions=decisions)
        verdicts[arm] = v
        print("%s presses=%d route %s -> %s (drop %d) d_army_med max=%s "
              "yard_low=%s outcome=%s decisions=%d"
              % (arm, v["presses"], v["route_first"], v["route_best"], drop,
                 v["army_med_max"], v["yard_low"], outcome, decisions))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    covered = set(ARMS) <= set(verdicts)
    m1 = covered and any(v["route_drop"] >= 30 for v in verdicts.values())
    m2 = covered and any(v["army_med_max"] >= 30 for v in verdicts.values())
    m3 = covered and all(v["decisions"] >= 2400 or
                         v["outcome"] in ("win", "loss")
                         for v in verdicts.values())
    print("%-44s %s" % ("M1 >=1 arm closes >=30 ground steps",
                        "PASS" if m1 else "FAIL"))
    print("%-44s %s" % ("M2 >=1 arm gets the median unit out",
                        "PASS" if m2 else "FAIL"))
    print("%-44s %s" % ("M3 no silent stop", "PASS" if m3 else "FAIL"))
    print("M4 report %s" % {a: (v["presses"], v["yard_low"], v["decisions"])
                            for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
