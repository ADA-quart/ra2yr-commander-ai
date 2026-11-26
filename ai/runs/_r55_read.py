"""r55 verdicts: does the siege at acceptance length actually finish the base?

r54 proved the route fix (env7 walked 78 -> 5 ground steps, yard 1000 -> 219)
but stopped at its own 4000-step cap with the enemy on 4 structures.  A result
is only a win when the engine says so (terminal kind=2) or the last sample has
no enemy structures left; a run that merely stopped is reported as CUT.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r55"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]

TERM = re.compile(r"DAGGER_TERMINAL step=(\d+) frame=\S+ kind=(\d+) "
                  r"verdict=(\w+)")
OUT = re.compile(r"DAGGER_OUTCOME verdict=(\S+) decisions=(\d+)")
DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+) enemy_yard=(\d+) .*?army=(\d+) .*?"
    r"atk_val=(\d+)")
ATK = re.compile(r"DAGGER_ATK step=(\d+) .*?hp=(\d+) bld=(\d+) "
                 r"tname=(\S+)")
PATH = re.compile(r"-p(\d+)")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        kind = -1
        term_step = -1
        outcome = "-"
        decisions = 0
        last_def = None
        yard: dict[tuple[int, int], list[int]] = {}
        route: list[int] = []
        for line in log.read_text(errors="replace").splitlines():
            m = TERM.search(line)
            if m:
                term_step = int(m.group(1))
                kind = int(m.group(2))
                continue
            m = OUT.search(line)
            if m:
                outcome = m.group(1)
                decisions = int(m.group(2))
                continue
            m = DEF.search(line)
            if m:
                last_def = tuple(int(x) for x in m.groups())
                continue
            m = ATK.search(line)
            if m and int(m.group(3)) == 1 and "construction_yard" in \
                    m.group(4):
                yard.setdefault((0, 0), []).append(int(m.group(2)))
                p = PATH.search(line)
                if p:
                    route.append(int(p.group(1)))
        own_bld = last_def[1] if last_def else -1
        enemy_bld = last_def[3] if last_def else -1
        enemy_hp = last_def[4] if last_def else -1
        enemy_yard = last_def[5] if last_def else -1
        army = last_def[6] if last_def else -1
        atk_val = last_def[7] if last_def else -1
        last_step = last_def[0] if last_def else 0
        win = kind == 2 or enemy_bld == 0
        yard_low = min(yard[(0, 0)]) if yard else -1
        v = dict(win=win, kind=kind, outcome=outcome, decisions=decisions,
                 last_step=last_step, own_bld=own_bld, enemy_bld=enemy_bld,
                 enemy_hp=enemy_hp, enemy_yard=enemy_yard, army=army,
                 atk_val=atk_val, yard_low=yard_low,
                 route_last=route[-1] if route else -1)
        verdicts[arm] = v
        print("%s kind=%d outcome=%s steps=%d own_bld=%d enemy_bld=%d "
              "enemy_hp=%d enemy_yard=%d army=%d atk_val=%d yard_low=%s "
              "route=%s"
              % (arm, kind, outcome, max(last_step, decisions), own_bld,
                 enemy_bld, enemy_hp, enemy_yard, army, atk_val, yard_low,
                 v["route_last"]))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    covered = set(ARMS) <= set(verdicts)
    x1 = covered and any(v["win"] for v in verdicts.values())
    x2 = covered and sum(1 for v in verdicts.values()
                         if 0 <= v["enemy_bld"] <= 5) >= 2
    x3 = covered and all(v["decisions"] >= 5900 or v["outcome"] in
                         ("win", "loss") for v in verdicts.values())
    print("%-44s %s" % ("X1 at least one win", "PASS" if x1 else "FAIL"))
    print("%-44s %s" % ("X2 >=2 arms end with enemy_bld <= 5",
                        "PASS" if x2 else "FAIL"))
    print("%-44s %s" % ("X3 no silent stop", "PASS" if x3 else "FAIL"))
    print("X4 report %s"
          % {a: (v["win"], v["own_bld"], v["enemy_bld"], v["army"],
                 v["decisions"]) for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
