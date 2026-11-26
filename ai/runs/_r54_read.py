"""r54 verdicts: a building press must move the yard's own HP.

r53 could name the yard (bld=1) but the march cell was a shore cell 19 cells
short, so the HP column of every yard press read 1000.  This reader tracks the
HP column of construction-yard presses and the -pN ground-distance suffix of
the march reason, so "the army advanced along the route" and "the structure
lost HP" stay separate claims.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r54"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]

ATK = re.compile(
    r"DAGGER_ATK step=(\d+) slot=(\d+) cell=\((-?\d+), (-?\d+)\) hp=(\d+) "
    r"bld=(\d+) tname=(\S+) strike=(-?\d+) ok=(\w+) cmds=(\d+) why=(\S+)")
PATH = re.compile(r"-p(\d+)")
DEF = re.compile(r"DAGGER_DEF step=(\d+) .*?bld=(\d+) ")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME)")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        # Group by cell: `slot` is an index into the packed object array and
        # shifts whenever any object dies or spawns, so keying on it split one
        # untouched yard into five "targets" on the r53 dry run.
        yard: dict[tuple[int, int, str], list[tuple[int, int]]] = {}
        route: list[tuple[int, int]] = []
        bld2600 = -1
        last_step = 0
        ended = False
        for line in log.read_text(errors="replace").splitlines():
            m = DEF.search(line)
            if m:
                step = int(m.group(1))
                if step <= 2600:
                    bld2600 = int(m.group(2))
                last_step = max(last_step, step)
                continue
            if END.match(line):
                ended = True
                continue
            m = ATK.search(line)
            if not m:
                continue
            step = int(m.group(1))
            last_step = max(last_step, step)
            tname = m.group(7)
            if int(m.group(6)) != 1 or "construction_yard" not in tname:
                continue
            key = (int(m.group(3)), int(m.group(4)), tname)
            yard.setdefault(key, []).append((step, int(m.group(5))))
            p = PATH.search(m.group(11))
            if p:
                route.append((step, int(p.group(1))))

        hp_drop = 0
        series = []
        for (cx, cy, tname), pts in yard.items():
            first = pts[0][1]
            low = min(h for _, h in pts)
            if low < first:
                hp_drop += 1
            series.append(((cx, cy), tname, pts[0][0], first, low,
                           pts[-1][1], len(pts)))
        route_drop = 0
        if len(route) >= 3:
            route_drop = route[0][1] - min(p for _, p in route)
        v = dict(yard_series=series, hp_drop=hp_drop,
                 route_first=route[0][1] if route else -1,
                 route_last=route[-1][1] if route else -1,
                 route_best=min((p for _, p in route), default=-1),
                 route_drop=route_drop, bld2600=bld2600,
                 last_step=last_step, ended=ended)
        verdicts[arm] = v
        for cell, tname, step0, first, low, last, n in series:
            print("%s yard cell=%s %s presses=%d step0=%d hp %d -> low %d "
                  "-> last %d"
                  % (arm, cell, tname, n, step0, first, low, last))
        print("%s hp_drop=%d route %d -> %d (best %d) bld@2600=%d "
              "last=%d ended=%s"
              % (arm, hp_drop, v["route_first"], v["route_last"],
                 v["route_best"], bld2600, last_step, ended))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    covered = {"env1", "env2", "env5", "env7"} <= set(verdicts)
    v1 = covered and sum(1 for v in verdicts.values() if v["hp_drop"]) >= 2
    v2 = covered and sum(1 for v in verdicts.values()
                         if v["route_drop"] >= 25) >= 2
    v3 = covered and all(v["last_step"] >= 3900 or v["ended"]
                         for v in verdicts.values())
    print("%-42s %s" % ("V1 >=2 arms damage the yard itself",
                        "PASS" if v1 else "FAIL"))
    print("%-42s %s" % ("V2 >=2 arms close >=25 ground steps",
                        "PASS" if v2 else "FAIL"))
    print("%-42s %s" % ("V3 no silent stop", "PASS" if v3 else "FAIL"))
    out = {}
    for arm in ARMS:
        if arm in verdicts:
            out[arm] = (verdicts[arm]["hp_drop"], verdicts[arm]["bld2600"],
                        verdicts[arm]["last_step"], verdicts[arm]["ended"])
    print("V4 report hp_drop/bld@2600/last/ended %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
