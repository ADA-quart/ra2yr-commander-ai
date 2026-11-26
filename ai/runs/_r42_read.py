"""Round 42 reader: Enter-onto-depot docking, plus the r39 regressions.

Round 41 sent `Mission::Move(2)` onto the depot and the vehicle idled 1.0 cells
out with HP flat: ClickMission's Move branch (0x6FFFD9B) is the raw move handler
([vtable+0x368]) and never asks the building for a dock, while its Enter branch
(0x6FFD11) calls the object's enter handler ([vtable+0x358]).  rulesmd
[GADEPT] `NumberImpassableRows=1` (only the west row is blocked) also means the
footprint centre is not a standable cell.  Round 42 sends `Mission::Enter` with
the depot as target -- the order a player's right-click produces.

Pre-registered criteria live in `_round42.sh`.  This script reads the
per-decision arm logs and the DLL's own `poc_result.txt`; that file is
append-only, so crash markers are only counted past the byte offsets logged in
`_r42_offsets.txt` before launch.
"""
from __future__ import annotations

import ast
import re
from collections import deque
from pathlib import Path

RUNS = Path(__file__).resolve().parent
INSTS = ("env1", "env2", "env5")
DEPOT = "service depot"
LAB = "battle lab"
WINDOW = 300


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
        "wrench": [], "depot_press": [], "hp": [], "codes": [], "guard": [],
        "defpos": [], "bld_rep_max": 0, "veh_rep_max": 0, "dock": [],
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
                    r"hp=(-?\d+) str=(\d+) money=(-?\d+) ok=(\w+) "
                    r"cmds=(\d+)", line)
                if not m:
                    continue
                row = {"step": int(m.group(1)), "group": m.group(2),
                       "ptr": int(m.group(4), 16), "hp": int(m.group(5)),
                       "money": int(m.group(7)),
                       "ok": m.group(8) == "True", "cmds": int(m.group(9))}
                if row["group"] == "SLOT":
                    out["depot_press"].append(row)
                else:
                    out["wrench"].append(row)
            elif line.startswith("DAGGER_REPAIR_CODE"):
                m = re.search(r"press_step=(\d+) seq=(\d+) state=(\d+) "
                              r"code=(-?\d+)", line)
                if m:
                    out["codes"].append({"press": int(m.group(1)),
                                         "state": int(m.group(3)),
                                         "code": int(m.group(4))})
            elif line.startswith("DAGGER_REPAIR_HP"):
                m = re.search(r"step=(\d+) money=(-?\d+) \[(.*)\]", line)
                if not m:
                    continue
                for row in ast.literal_eval("[" + m.group(3) + "]"):
                    ptr, s0, hp, _s, veh, dist = row[:6]
                    out["hp"].append(
                        {"step": int(m.group(1)), "ptr": int(ptr, 16),
                         "pressed": int(s0), "hp": int(hp),
                         "veh": int(veh), "dist": float(dist),
                         "money": int(m.group(2))})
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


def load_offsets() -> dict:
    """Byte offset of each poc_result.txt at launch (it is append-only)."""
    out = {}
    path = RUNS / "_r42_offsets.txt"
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def crash_line(inst: str, offsets: dict) -> str:
    """Last engine crash marker this round wrote, if this run crashed."""
    path = RUNS.parent / "instances" / inst / "poc_result.txt"
    if not path.exists():
        return ""
    start = offsets.get(inst, 0)
    tail: deque = deque(maxlen=40000)
    with path.open("rb") as fb:
        fb.seek(start)
        for raw in fb:
            tail.append(raw.decode("latin-1", errors="replace"))
    for line in reversed(tail):
        if "code=c0000005" in line or "code=80000003" in line:
            return line.strip()
    return ""


def hp_rose(presses, hp_rows) -> bool:
    for p in presses:
        if not (p["ok"] and p["cmds"] > 0):
            continue
        for h in hp_rows:
            if h["ptr"] != p["ptr"] or h["step"] <= p["step"]:
                continue
            if h["step"] - p["step"] > WINDOW:
                break
            if h["hp"] > p["hp"]:
                return True
    return False


def dock_arrived(presses, hp_rows) -> bool:
    """A sent vehicle's own HP sample puts it on (or beside) the pad."""
    for p in presses:
        if not (p["ok"] and p["cmds"] > 0):
            continue
        for h in hp_rows:
            if h["ptr"] != p["ptr"] or h["step"] <= p["step"]:
                continue
            if h["step"] - p["step"] > WINDOW:
                break
            if h["veh"] and 0 <= h["dist"] <= 1.5:
                return True
    return False


def wrench_landed(arm: dict) -> bool:
    """A wrench press the engine accepted (settled code 0) and HP rose after."""
    steps = {c["press"] for c in arm["codes"]
             if c["state"] == 2 and c["code"] == 0}
    chosen = [p for p in arm["wrench"] if p["step"] in steps]
    return hp_rose(chosen, arm["hp"])


def _dock_tail(arm: dict) -> str:
    tail = {}
    for p in arm["depot_press"]:
        if not (p["ok"] and p["cmds"] > 0):
            continue
        for h in arm["hp"]:
            if h["ptr"] != p["ptr"]:
                continue
            if h["veh"]:
                tail[h["ptr"]] = (h["step"], h["hp"], h["dist"], h["money"])
    return " ".join("0x%x@%d:hp=%d,d=%.1f,m=%d" % (k, *v)
                    for k, v in list(tail.items())[:3])


def _min_dist(arm: dict) -> float:
    """Closest a sent vehicle ever got to the pad, over all samples."""
    best = None
    for p in arm["depot_press"]:
        if not (p["ok"] and p["cmds"] > 0):
            continue
        for h in arm["hp"]:
            if h["ptr"] != p["ptr"] or h["step"] <= p["step"]:
                continue
            if h["step"] - p["step"] > 3000:
                continue
            if h["veh"] and h["dist"] >= 0 and (best is None
                                                or h["dist"] < best):
                best = h["dist"]
    return -1.0 if best is None else best


def main() -> int:
    offsets = load_offsets()
    rows = {}
    for inst in INSTS:
        path = RUNS / ("r42_%s.out.log" % inst)
        if not path.exists():
            print("%s MISSING" % inst)
            continue
        rows[inst] = parse(path)
    if not rows:
        print("NO ARMS")
        return 1

    p1 = True
    p2 = p3 = p5 = p6 = p7 = 0
    p4 = 0
    p4_nx = True
    for inst, r in rows.items():
        a1 = r["depot"] is None or (r["lab"] is not None
                                    and r["lab"] < r["depot"])
        p1 = p1 and a1
        arrived = dock_arrived(r["depot_press"], r["hp"])
        docked = hp_rose(r["depot_press"], r["hp"])
        p2 += int(arrived)
        p3 += int(docked)
        landed = wrench_landed(r)
        p4 += int(landed)
        if r["wrench"] or r["bld_rep_max"]:
            p4_nx = False
        last_def = r["defpos"][-1] if r["defpos"] else {"n": 0, "cells": []}
        d_spread = _spread(last_def["cells"])
        ok5 = last_def["n"] >= 3 and d_spread >= 6.0
        p5 += int(ok5)
        last_g = r["guard"][-1] if r["guard"] else {"n": 0, "distinct": 0}
        ok6 = last_g["distinct"] >= 3
        p6 += int(ok6)
        p7 += int(r["step"] >= 1800)
        codes = {}
        for c in r["codes"]:
            codes[(c["state"], c["code"])] = codes.get(
                (c["state"], c["code"]), 0) + 1
        w_money = r["wrench"][0]["money"] if r["wrench"] else -1
        crash = crash_line(inst, offsets)
        print("%s steps=%d end=%s | lab=%s depot=%s P1=%s | wrench n=%d "
              "landed=%s money0=%d bld_rep_max=%d | dock n=%d arrived=%s "
              "repaired=%s mind=%.1f veh_rep_max=%d %s | codes=%s | def n=%d "
              "spread=%.1f P5=%s | posts distinct=%d P6=%s"
              % (inst, r["step"], r["terminal"], r["lab"], r["depot"],
                 "PASS" if a1 else "FAIL", len(r["wrench"]), landed,
                 w_money, r["bld_rep_max"], len(r["depot_press"]), arrived,
                 docked, _min_dist(r), r["veh_rep_max"], _dock_tail(r), codes,
                 last_def["n"], d_spread, ok5,
                 last_g["distinct"], ok6))
        print("   engine crash: %s" % (crash or "none"))

    n = len(rows)
    need2 = max(1, (2 * n + 2) // 3)
    p4_verdict = ("PASS" if p4 >= 1
                  else ("NOT-EXERCISED" if p4_nx else "FAIL"))
    print("P1 lab-before-depot (all):         %s"
          % ("PASS" if p1 else "FAIL"))
    print("P2 dock: vehicle reached pad (>=1): %s" % ("PASS" if p2 >= 1
                                                      else "FAIL"))
    print("P3 dock: HP rose after press (>=1): %s  (the fix under test)"
          % ("PASS" if p3 >= 1 else "FAIL"))
    print("P4 wrench accepted + HP rose (>=1): %s" % p4_verdict)
    print("P5 defense ring (>=%d/%d):          %s"
          % (need2, n, "PASS" if p5 >= need2 else "FAIL"))
    print("P6 home posts distinct (>=%d/%d):   %s"
          % (need2, n, "PASS" if p6 >= need2 else "FAIL"))
    print("P7 completeness (all >=1800):       %s"
          % ("PASS" if p7 == n else "FAIL"))
    ok = (p1 and p2 >= 1 and p3 >= 1 and (p4 >= 1 or p4_nx) and
          p5 >= need2 and p6 >= need2 and p7 == n)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
