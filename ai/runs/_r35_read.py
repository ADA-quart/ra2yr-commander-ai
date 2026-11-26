"""Round 35 reader: lab-before-depot, wrench, depot docking, home ring.

Pre-registered criteria live in `_round35.sh`.  This script only reads the
per-decision log and prints PASS / FAIL / NOT-EXERCISED per arm and overall.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

RUNS = Path(__file__).resolve().parent
INSTS = ("env1", "env2", "env5")
DEPOT = "service depot"
LAB = "battle lab"
SPREAD_WINDOW = 300


def _cells(line: str):
    m = re.search(r"cells=(\[.*?\])(?:\s|$)", line)
    if not m:
        return []
    try:
        return [tuple(c) for c in ast.literal_eval(m.group(1))]
    except (ValueError, SyntaxError):
        return []


def _spread(cells) -> float:
    if len(cells) < 2:
        return 0.0
    return max(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
               for i, a in enumerate(cells) for b in cells[i + 1:])


def parse(path: Path) -> dict:
    out = {
        "lab": None, "depot": None, "step": 0, "terminal": None,
        "wrench": [], "depot_press": [], "hp": [], "guard": [], "defpos": [],
        "bld_rep_max": 0, "veh_rep_max": 0,
    }
    with path.open("r", encoding="latin-1", errors="replace") as fh:
        for line in fh:
            if line.startswith("DAGGER_PRESS"):
                m = re.search(r"step=(\d+) item=(.*?) cost=", line)
                if not m:
                    continue
                step, name = int(m.group(1)), m.group(2).lower()
                if "construction vehicle" in name:
                    continue
                if DEPOT in name and out["depot"] is None:
                    out["depot"] = step
                elif LAB in name and out["lab"] is None:
                    out["lab"] = step
            elif line.startswith("DAGGER_REPAIR "):
                m = re.search(
                    r"step=(\d+) .*?group=(\w+) slot=(-?\d+) ptr=0x(\w+) "
                    r"hp=(-?\d+) str=(\d+) ok=(\w+) cmds=(\d+)", line)
                if not m:
                    continue
                row = {"step": int(m.group(1)), "group": m.group(2),
                       "ptr": int(m.group(4), 16), "hp": int(m.group(5)),
                       "ok": m.group(7) == "True", "cmds": int(m.group(8))}
                if row["group"] == "SLOT":
                    out["depot_press"].append(row)
                else:
                    out["wrench"].append(row)
            elif line.startswith("DAGGER_REPAIR_HP"):
                m = re.search(r"step=(\d+) \[(.*)\]", line)
                if not m:
                    continue
                for row in ast.literal_eval("[" + m.group(2) + "]"):
                    ptr, s0, hp, _s = row[:4]
                    out["hp"].append(
                        {"step": int(m.group(1)), "ptr": int(ptr, 16),
                         "pressed": int(s0), "hp": int(hp)})
            elif line.startswith("DAGGER_GUARD"):
                m = re.search(r"step=(\d+) n=(\d+) distinct=(\d+) "
                              r"bld_rep=(\d+) veh_rep=(\d+)", line)
                if m:
                    out["guard"].append(
                        {"step": int(m.group(1)), "n": int(m.group(2)),
                         "distinct": int(m.group(3)),
                         "bld_rep": int(m.group(4)),
                         "veh_rep": int(m.group(5)),
                         "cells": _cells(line)})
                    out["bld_rep_max"] = max(out["bld_rep_max"],
                                             int(m.group(4)))
                    out["veh_rep_max"] = max(out["veh_rep_max"],
                                             int(m.group(5)))
            elif line.startswith("DAGGER_DEFPOS"):
                m = re.search(r"step=(\d+) n=(\d+)", line)
                if m:
                    out["defpos"].append({"step": int(m.group(1)),
                                          "n": int(m.group(2)),
                                          "cells": _cells(line)})
            elif line.startswith("DAGGER_STEP"):
                m = re.search(r"step=(\d+)", line)
                if m:
                    out["step"] = max(out["step"], int(m.group(1)))
            elif line.startswith("DAGGER_TERMINAL"):
                out["terminal"] = line.strip()
    return out


def hp_rose(presses, hp_rows) -> bool:
    for p in presses:
        if not (p["ok"] and p["cmds"] > 0):
            continue
        for h in hp_rows:
            if h["ptr"] != p["ptr"] or h["step"] <= p["step"]:
                continue
            if h["step"] - p["step"] > SPREAD_WINDOW:
                break
            if h["hp"] > p["hp"]:
                return True
    return False


def main() -> int:
    rows = {}
    for inst in INSTS:
        path = RUNS / ("r35_%s.out.log" % inst)
        if not path.exists():
            print("%s MISSING" % inst)
            continue
        rows[inst] = parse(path)

    if not rows:
        print("NO ARMS")
        return 1

    p1_ok = True
    p2_pass = p2_nx = p3_pass = p3_nx = p4_pass = p5_pass = p6_pass = 0
    for inst, r in rows.items():
        p1 = r["depot"] is None or (
            r["lab"] is not None and r["lab"] < r["depot"])
        p1_ok = p1_ok and p1
        w_ok = hp_rose(r["wrench"], r["hp"])
        w_nx = not r["wrench"] and r["bld_rep_max"] == 0
        d_ok = hp_rose(r["depot_press"], r["hp"])
        d_nx = not r["depot_press"] and r["veh_rep_max"] == 0
        p2_pass += int(w_ok)
        p2_nx += int(w_nx and not w_ok)
        p3_pass += int(d_ok)
        p3_nx += int(d_nx and not d_ok)
        last_def = r["defpos"][-1] if r["defpos"] else {"n": 0, "cells": []}
        d_spread = _spread(last_def["cells"])
        p4 = last_def["n"] >= 3 and d_spread >= 6.0
        p4_pass += int(p4)
        spread_rows = [g for g in r["guard"] if g["n"] >= 4]
        last_g = r["guard"][-1] if r["guard"] else {"n": 0, "distinct": 0}
        p5 = bool(spread_rows) and last_g["distinct"] >= 3
        p5_pass += int(p5)
        p6_pass += int(r["step"] >= 1500)
        print("%s steps=%d end=%s | lab=%s depot=%s P1=%s | wrench "
              "press=%d ok=%d rise=%s bld_rep_max=%d | depot press=%d rise=%s "
              "veh_rep_max=%d | def n=%d spread=%.1f P4=%s | guard n=%d "
              "distinct=%d P5=%s"
              % (inst, r["step"], r["terminal"], r["lab"], r["depot"],
                 "PASS" if p1 else "FAIL", len(r["wrench"]),
                 sum(1 for p in r["wrench"] if p["ok"] and p["cmds"] > 0),
                 w_ok, r["bld_rep_max"], len(r["depot_press"]), d_ok,
                 r["veh_rep_max"], last_def["n"], d_spread, p4,
                 last_g["n"], last_g["distinct"], p5))

    n = len(rows)
    need2 = max(1, (2 * n + 2) // 3)
    print("P1 lab-before-depot (all):        %s" % ("PASS" if p1_ok else "FAIL"))
    print("P2 wrench HP rise (>=%d/%d):       %s  (not-exercised arms: %d)"
          % (need2, n, "PASS" if p2_pass >= need2 else "FAIL", p2_nx))
    print("P3 depot dock HP rise (>=1/%d):    %s  (not-exercised arms: %d)"
          % (n, "PASS" if p3_pass >= 1 else "FAIL", p3_nx))
    print("P4 defense ring (>=%d/%d):         %s"
          % (need2, n, "PASS" if p4_pass >= need2 else "FAIL"))
    print("P5 army posts distinct (>=%d/%d):  %s"
          % (need2, n, "PASS" if p5_pass >= need2 else "FAIL"))
    print("P6 run completeness (all >=1500):  %s"
          % ("PASS" if p6_pass == n else "FAIL"))
    return 0 if (p1_ok and p2_pass >= need2 and p3_pass >= 1 and
                 p4_pass >= need2 and p5_pass >= need2 and p6_pass == n) else 1


if __name__ == "__main__":
    raise SystemExit(main())
