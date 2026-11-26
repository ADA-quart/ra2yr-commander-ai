"""Correlate each r44 depot press with the tracked vehicle's HP and cells.

A press is the only claim the adapter makes; the HP column is the claim's
consequence.  The park offset is carried in the press reason
(``repair-vehicle[dx,dy]``) so a rise can be attributed to the cell the order
named.  Output is one line per press plus a per-offset verdict.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r44p"
ARMS = sys.argv[2:] or ["env1", "env2", "env3", "env5", "env6", "env7"]

PRESS = re.compile(
    r"DAGGER_REPAIR step=(\d+).*group=SLOT slot=(\d+) ptr=(0x[0-9a-f]+) "
    r"hp=(\d+) str=(\d+).*ok=(\w+) cmds=(\d+) why=([^\s]+)")
ROW = re.compile(
    r"\('(0x[0-9a-f]+)', (\d+), (\d+), (\d+), (-?\d+), (-?[\d.]+), "
    r"\((-?\d+), (-?\d+)\)\)")
MISSION = re.compile(r"DAGGER_MISSION step=(\d+) depot=\((-?\d+), (-?\d+)\) (.*)")

hits: dict[tuple[str, str], int] = {}
for arm in ARMS:
    log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
    if not log.exists():
        print("%s MISSING" % arm)
        continue
    text = log.read_text(errors="replace").splitlines()
    series: dict[str, list[tuple[int, int, float, tuple[int, int]]]] = {}
    missions: dict[str, list[tuple[int, int]]] = {}
    presses: list[tuple[int, str, int, int, str]] = []
    for line in text:
        m = ROW.search(line)
        if m:
            ptr, s0, hp, _s, veh, d, cx, cy = m.groups()
            if int(veh) == 1:
                series.setdefault(ptr, []).append(
                    (int(s0), int(hp), float(d), (int(cx), int(cy))))
            continue
        m = PRESS.search(line)
        if m:
            presses.append((int(m.group(1)), m.group(3), int(m.group(4)),
                            int(m.group(5)), m.group(8)))
            continue
        m = MISSION.search(line)
        if m:
            for item in m.group(4).split("'"):
                mm = re.match(r"(0x[0-9a-f]+):m(\d+):code(\d+)@(\d+)", item)
                if mm:
                    missions.setdefault(mm.group(1), []).append(
                        (int(mm.group(4)), int(mm.group(2))))
    for step, ptr, hp0, str0, why in presses:
        pts = series.get(ptr) or []
        windows = [p for p in pts if step <= p[0] <= step + 300]
        best = max((p[1] for p in windows), default=hp0)
        cells = []
        for p in windows:
            if not cells or cells[-1] != p[3]:
                cells.append(p[3])
        ms = [m for m in missions.get(ptr, []) if step <= m[0] <= step + 300]
        mtxt = ",".join("m%d@%d" % (mm, ss) for ss, mm in ms[-2:])
        hit = best > hp0
        print("%s step=%d %s hp %d/%d -> %d %s why=%s cells=%s %s"
              % (arm, step, ptr, hp0, str0, best,
                 "RISE" if hit else "flat", why, cells[:6], mtxt))
        key = (arm, why)
        hits[key] = hits.get(key, 0) + (1 if hit else 0)
    total = sum(1 for p in presses)
    rises = sum(1 for step, ptr, hp0, str0, why in presses
                if max((p[1] for p in (series.get(ptr) or [])
                        if step <= p[0] <= step + 300), default=hp0) > hp0)
    print("%s presses=%d rises=%d" % (arm, total, rises))

print("\noffset verdict (arm, why) -> rises")
for key in sorted(hits):
    print("%-24s %s" % (key, hits[key]))
