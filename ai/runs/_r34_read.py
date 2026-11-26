"""Round 34 reader: was the Service Depot still built before the Airforce HQ?

Reads the per-decision press log (DAGGER_PRESS now covers BUILD as well as
PRODUCE) and the terminal line.  Prints one row per arm and the pre-registered
verdict.
"""
from __future__ import annotations

import re
from pathlib import Path

RUNS = Path(__file__).resolve().parent

DEPOT = "service depot"
RADAR = "airforce command"
LAB = "battle lab"
PRISM = "prism"


def first_press(path: Path) -> dict:
    out = {"depot": None, "radar": None, "lab": None, "prism": None}
    lines = 0
    with path.open("r", encoding="latin-1", errors="replace") as fh:
        for line in fh:
            if not line.startswith("DAGGER_PRESS"):
                continue
            lines += 1
            m = re.search(r"step=(\d+) item=([^\n]*?) cost=", line)
            if not m:
                continue
            step, name = int(m.group(1)), m.group(2).lower()
            if "construction vehicle" in name:
                key = None
            elif DEPOT in name:
                key = "depot"
            elif RADAR in name:
                key = "radar"
            elif LAB in name:
                key = "lab"
            elif PRISM in name:
                key = "prism"
            else:
                key = None
            if key and out[key] is None:
                out[key] = step
    out["press_lines"] = lines
    return out


def tail_state(path: Path) -> dict:
    out = {"steps": 0, "end": None, "army": 0, "bld": 0, "money": 0}
    with path.open("r", encoding="latin-1", errors="replace") as fh:
        for line in fh:
            if line.startswith("DAGGER_STEP"):
                m = re.search(r"step=(\d+)", line)
                if m:
                    out["steps"] = int(m.group(1))
            elif line.startswith("DAGGER_STATE"):
                m = re.search(r"money=(\d+) mobile=(\d+)", line)
                if m:
                    out["money"] = int(m.group(1))
                    out["army"] = int(m.group(2))
            elif line.startswith("DAGGER_DEF"):
                m = re.search(r"bld=(\d+)", line)
                if m:
                    out["bld"] = int(m.group(1))
            elif line.startswith("DAGGER_TERMINAL"):
                out["end"] = line.strip()
    return out


def main() -> int:
    rows = []
    for inst in ("env1", "env2", "env5"):
        path = RUNS / ("r34_%s.out.log" % inst)
        if not path.exists():
            print("%s MISSING" % inst)
            continue
        press = first_press(path)
        state = tail_state(path)
        order_ok = (press["depot"] is None or
                    (press["radar"] is not None and
                     press["radar"] <= press["depot"]))
        print("%s steps=%d end=%s army=%d bld=%d money=%d | depot=%s "
              "radar=%s lab=%s prism=%s | P1=%s"
              % (inst, state["steps"], state["end"], state["army"],
                 state["bld"], state["money"], press["depot"],
                 press["radar"], press["lab"], press["prism"],
                 "PASS" if order_ok else "FAIL"))
        rows.append((inst, press, state, order_ok))

    if not rows:
        print("NO ARMS")
        return 1
    p1 = all(r[3] for r in rows)
    p2 = sum(1 for r in rows
             if r[1]["radar"] is not None and r[1]["radar"] <= 950) >= \
        max(1, (2 * len(rows) + 2) // 3)
    p3 = any(r[1]["lab"] is not None and r[1]["lab"] <= 1600 for r in rows)
    p4 = all(r[2]["end"] is None or "win" in r[2]["end"] or
             "loss" in r[2]["end"] for r in rows)
    print("P1 depot-never-before-radar: %s" % ("PASS" if p1 else "FAIL"))
    print("P2 radar-by-950:             %s" % ("PASS" if p2 else "FAIL"))
    print("P3 lab-by-1600:              %s" % ("PASS" if p3 else "FAIL"))
    print("P4 run-completeness:         %s" % ("PASS" if p4 else "FAIL"))
    return 0 if (p1 and p2 and p3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
