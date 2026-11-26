"""r45 verdicts: the dock cell, the support-building ring, and the regressions.

One line per repair press plus the pre-registered criteria P1-P8.  A press is
the claim the adapter makes; the HP column of the same object pointer is its
consequence, so a rise inside the 300-decision window is the evidence.  The
press reason carries the cell the order named (``repair-vehicle[x,y]``) and the
HP rows carry the vehicle's actual cell, so "the order landed on the pad" and
"the pad healed the vehicle" stay separate claims.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r45"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
WINDOW = 300

PRESS = re.compile(
    r"DAGGER_REPAIR step=(\d+).*group=(\w+) slot=(\d+) ptr=(0x[0-9a-f]+) "
    r"hp=(\d+) str=(\d+) money=(-?\d+) ok=(\w+) cmds=(\d+) why=([^\s]+)")
ROW = re.compile(
    r"\('(0x[0-9a-f]+)', (\d+), (\d+), (\d+), (-?\d+), (-?[\d.]+), "
    r"\((-?\d+), (-?\d+)\)\)")
CODE = re.compile(
    r"DAGGER_REPAIR_CODE step=(\d+) press_step=(\d+) seq=(\d+) "
    r"state=(\d+) code=(\d+)")
SUPPORT = re.compile(r"DAGGER_SUPPORT step=(\d+) yard=\((-?\d+), (-?\d+)\) (.*)")
SUPITEM = re.compile(r"\('([^']*)', \((-?\d+), (-?\d+)\), (-?[\d.]+)\)")
DEFPOS = re.compile(r"DAGGER_DEFPOS step=(\d+) n=(\d+) cells=\[(.*)\]")
GUARD = re.compile(r"DAGGER_GUARD step=(\d+) n=(\d+) distinct=(\d+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")


def spread(cells: list[tuple[int, int]]) -> float:
    best = 0.0
    for i in range(len(cells)):
        for j in range(i + 1, len(cells)):
            d = ((cells[i][0] - cells[j][0]) ** 2
                 + (cells[i][1] - cells[j][1]) ** 2) ** 0.5
            best = max(best, d)
    return round(best, 1)


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        presses: list[dict] = []
        rows: dict[str, list[tuple]] = {}
        codes: list[tuple[int, int, int]] = []
        support: list[tuple[int, tuple[int, int], dict]] = []
        defpos: tuple[int, list] = (0, [])
        guard: tuple[int, int] = (0, 0)
        last_step = 0
        for line in log.read_text(errors="replace").splitlines():
            m = STEP.search(line)
            if m:
                last_step = max(last_step, int(m.group(1)))
            m = ROW.search(line)
            if m:
                ptr, s0, hp, str0, veh, d, cx, cy = m.groups()
                rows.setdefault(ptr, []).append(
                    (int(s0), int(hp), int(str0), int(veh), float(d),
                     (int(cx), int(cy))))
                continue
            m = PRESS.search(line)
            if m:
                presses.append(dict(
                    step=int(m.group(1)), group=m.group(2),
                    slot=int(m.group(3)), ptr=m.group(4),
                    hp=int(m.group(5)), str0=int(m.group(6)),
                    money=int(m.group(7)), ok=m.group(8) == "True",
                    cmds=int(m.group(9)), why=m.group(10)))
                continue
            m = CODE.search(line)
            if m:
                codes.append((int(m.group(2)), int(m.group(4)),
                              int(m.group(5))))
                continue
            m = SUPPORT.search(line)
            if m:
                items = {}
                for it in SUPITEM.finditer(m.group(4)):
                    items[it.group(1)] = ((int(it.group(2)), int(it.group(3))),
                                          float(it.group(4)))
                support.append((int(m.group(1)),
                                (int(m.group(2)), int(m.group(3))), items))
                continue
            m = DEFPOS.search(line)
            if m:
                cells = [(int(a), int(b))
                         for a, b in re.findall(r"\((-?\d+), (-?\d+)\)",
                                                m.group(3))]
                defpos = (int(m.group(1)), cells)
                continue
            m = GUARD.search(line)
            if m:
                guard = (int(m.group(1)), int(m.group(3)))

        # --- presses and their HP consequence -------------------------------
        def rise(p: dict) -> tuple[int, list, list]:
            pts = rows.get(p["ptr"]) or []
            win = [r for r in pts if p["step"] <= r[0] <= p["step"] + WINDOW]
            best = max((r[1] for r in win), default=p["hp"])
            cells = []
            pad = None
            mm = re.match(r"repair-vehicle\[(-?\d+),(-?\d+)\]", p["why"])
            if mm:
                pad = (int(mm.group(1)), int(mm.group(2)))
            seen = []
            for r in win:
                if not seen or seen[-1] != r[5]:
                    seen.append(r[5])
                cells.append(r[5])
            dmin = None
            if pad:
                dmin = min((round((((c[0] - pad[0]) ** 2
                                    + (c[1] - pad[1]) ** 2) ** 0.5), 1)
                            for c in cells), default=None)
            return best, seen[:6], [] if dmin is None else [dmin]

        veh_ok = 0
        bld_ok = 0
        for p in presses:
            best, cells, dmin = rise(p)
            hit = best > p["hp"]
            if p["group"] == "SLOT":
                veh_ok += int(hit)
            else:
                bld_ok += int(hit)
                cells = [r[5] for r in (rows.get(p["ptr"]) or [])
                         if p["step"] <= r[0] <= p["step"] + WINDOW][:4]
                dmin = []
            print("%s step=%d %s %s hp %d/%d -> %d %s why=%s cells=%s "
                  "dpad=%s money=%d ok=%s"
                  % (arm, p["step"], p["ptr"], p["group"], p["hp"], p["str0"],
                     best, "RISE" if hit else "flat", p["why"], cells,
                     dmin, p["money"], p["ok"]))

        # --- support ring (P1 order, P8 radius) -----------------------------
        dep_first = next((s for s, _y, it in support
                          if any("depot" in n for n in it)), None)
        lab_first = next((s for s, _y, it in support
                          if any("lab" in n for n in it)), None)
        both = [(s, y, it) for s, y, it in support
                if any("depot" in n for n in it)
                and any("lab" in n for n in it)]
        radii = []
        if both:
            _s, _y, _it = both[-1]
            for name, (cell, r) in _it.items():
                if "depot" in name or "lab" in name:
                    radii.append((name, r))
        print("%s support depot_first=%s lab_first=%s radii@last=%s"
              % (arm, dep_first, lab_first, radii))

        ok_code = [c for c in codes if c[1] == 2 and c[2] == 0]
        verdicts[arm] = dict(
            veh_presses=sum(1 for p in presses if p["group"] == "SLOT"),
            veh_rises=veh_ok,
            bld_presses=sum(1 for p in presses if p["group"] != "SLOT"),
            bld_rises=bld_ok,
            wrench_settled=len(ok_code),
            depot_first=dep_first, lab_first=lab_first,
            radii=radii,
            defs=defpos, posts=guard[1], last_step=last_step)

    print("\n==== criteria ====")
    arms = list(verdicts)
    if not arms:
        print("no logs")
        return 1
    p1 = all((v["depot_first"] is None or v["lab_first"] is None
              or v["depot_first"] >= v["lab_first"]) for v in verdicts.values())
    p1_meas = any(v["depot_first"] is not None and v["lab_first"] is not None
                  for v in verdicts.values())
    p2 = any(v["veh_rises"] for v in verdicts.values())
    p3 = sum(1 for v in verdicts.values() if v["veh_rises"]) >= 2
    p4 = any(v["wrench_settled"] and v["bld_rises"] for v in verdicts.values())
    p5 = sum(1 for v in verdicts.values()
             if len(v["defs"][1]) >= 3 and spread(v["defs"][1]) >= 6.0) >= 2
    p6 = sum(1 for v in verdicts.values() if v["posts"] >= 3) >= 2
    p7 = all(v["last_step"] >= 2600 for v in verdicts.values())
    p8 = sum(1 for v in verdicts.values()
             if v["radii"] and all(r <= 5.5 for _n, r in v["radii"])) >= 2
    for name, val, note in (
            ("P1 depot not before lab", p1,
             "measured=%s" % p1_meas),
            ("P2 a vehicle stands on the pad", p2, ""),
            ("P3 >=2 arms heal a docked vehicle", p3, ""),
            ("P4 wrench settles and heals", p4, ""),
            ("P5 >=2 arms: 3+ defenses spread>=6", p5, ""),
            ("P6 >=2 arms: 3+ idle-army posts", p6, ""),
            ("P7 all arms reach 2600", p7, ""),
            ("P8 >=2 arms: depot+lab within 5.5", p8, "")):
        print("%-38s %s %s" % (name, "PASS" if val else "FAIL", note))
    print("presses/rises %s" % {a: (v["veh_presses"], v["veh_rises"],
                                    v["bld_presses"], v["bld_rises"])
                                for a, v in verdicts.items()})
    print("last_step %s" % {a: v["last_step"] for a, v in verdicts.items()})
    print("defenses %s" % {a: (len(v["defs"][1]),
                               spread(v["defs"][1])) for a, v in verdicts.items()})
    print("posts %s" % {a: v["posts"] for a, v in verdicts.items()})
    print("radii %s" % {a: v["radii"] for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
