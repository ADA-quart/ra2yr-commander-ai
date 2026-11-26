"""r62 verdicts: the siege army out-ranges the base ring.

r61 (4 arms, 6000 decisions) sent a Grizzly/Mirage group (range 5.0 / 7.0) into
a Tesla Coil (7.0) / Prism Cannon (8.0) ring: env5 went 20 -> 6 units in fifty
decisions with the enemy yard on 1000 HP and `enemy_bld_hp` unchanged; env1 and
env7 pressed the same yard 5-6 times and also left it on 1000.  Only env5 ever
fielded Prism Tanks (peak 2), because `_first_item` buys the cheapest legal
entry.

The change under test (env/commander_teacher.py):
  * `_siege_tank_item` buys the Prism Tank (range 10.0) up to six instead of
    the cheapest legal unit, on the same production decisions;
  * `_standoff_cell` presses a cell 8.5..9.25 out from the yard -- outside a
    Tesla Coil (7.0) and a Prism Cannon (8.0), inside the tank's own 10.0 --
    whenever at least 40% (minimum 3) of the combat group reaches 9 cells.

Pre-registered (AIDifficulty=0, arctic_circle, HSJJ_SIEGE=1):
  S1 >=2 arms field >=3 Prism Tanks at once           (r61 bought 2/0/7/0
     all game -- only env5 could ever have had three at once, and its top-four
     composition never showed more than two)
  S2 >=1 arm brings the enemy yard below 900 HP        (r61: 1000 x4)
  X1 >=1 win (terminal kind=2 or enemy_bld 0)
  X2 >=2 arms end with enemy_bld <= 5
  X3 no silent stop: >=5900 decisions or a logged episode end
  X4 reported: own/enemy structures, army, prism peak, yard low, decisions
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r62"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]

TERM = re.compile(r"DAGGER_TERMINAL step=(\d+) frame=\S+ kind=(\d+) "
                  r"verdict=(\w+)")
OUT = re.compile(r"DAGGER_OUTCOME verdict=(\S+) decisions=(\d+)")
REASONS = re.compile(r"DAGGER_REASONS (.*)$")
PRESS = re.compile(r"DAGGER_PRESS step=\d+ item=(.+?) cost=(\d+) "
                   r"ok=(\w+) cmds=(\d+)")
PRISM = re.compile(r"Prism_Tank:(\d+)")


def fields(line: str) -> dict[str, str]:
    """Every ``key=value`` token on a DAGGER_DEF line; no value holds a space."""
    out = {}
    for token in line.split():
        if "=" in token:
            key, value = token.split("=", 1)
            out[key] = value
    return out


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        kind, outcome, decisions = -1, "-", 0
        withdraw = 0
        last = None
        prism_peak = 0
        yard_low = None
        yard_low_step = -1
        standoff = 0
        siege_yard = 0
        building = 0
        prism_presses = 0
        prism_landed = 0
        for line in log.read_text(errors="replace").splitlines():
            m = TERM.search(line)
            if m:
                kind = int(m.group(2))
                continue
            m = OUT.search(line)
            if m:
                outcome, decisions = m.group(1), int(m.group(2))
                continue
            m = REASONS.search(line)
            if m:
                w = re.search(r"withdraw-outmatched=(\d+)", m.group(1))
                if w:
                    withdraw = int(w.group(1))
                continue
            m = PRESS.search(line)
            if m:
                if m.group(1) == "Prism Tank":
                    prism_presses += 1
                    if m.group(3) == "True" and int(m.group(4)) > 0:
                        prism_landed += 1
                continue
            if line.startswith("DAGGER_ATK "):
                if "reason=siege-standoff" in line:
                    standoff += 1
                elif "reason=siege-yard" in line:
                    siege_yard += 1
                elif "reason=attack-building-cell" in line:
                    building += 1
                continue
            if not line.startswith("DAGGER_DEF "):
                continue
            f = fields(line)
            last = f
            if "prism" in f:
                count = int(f["prism"])
            else:
                # r61 logs predate the field; `own=` keeps only the top four
                # types, so this is a floor, not the real count.
                found = PRISM.search(f.get("own", ""))
                count = int(found.group(1)) if found else 0
            prism_peak = max(prism_peak, count)
            hp = int(f.get("yard_hp", "-1"))
            if hp >= 0 and (yard_low is None or hp < yard_low):
                yard_low = hp
                yard_low_step = int(f.get("step", "-1"))
        own_bld = int(last.get("bld", -1)) if last else -1
        enemy_bld = int(last.get("enemy_bld", -1)) if last else -1
        enemy_hp = int(last.get("enemy_bld_hp", -1)) if last else -1
        army = int(last.get("army", -1)) if last else -1
        last_step = int(last.get("step", 0)) if last else 0
        win = kind == 2 or enemy_bld == 0
        v = dict(win=win, kind=kind, outcome=outcome, decisions=decisions,
                 last_step=last_step, own_bld=own_bld, enemy_bld=enemy_bld,
                 enemy_hp=enemy_hp, army=army, prism_peak=prism_peak,
                 yard_low=(-1 if yard_low is None else yard_low),
                 yard_low_step=yard_low_step, withdraw=withdraw,
                 standoff=standoff, siege_yard=siege_yard,
                 building=building, prism_presses=prism_presses,
                 prism_landed=prism_landed)
        verdicts[arm] = v
        print("%s kind=%d outcome=%s steps=%d own_bld=%d enemy_bld=%d "
              "enemy_hp=%d army=%d prism_peak=%d prism_press=%d/%d "
              "yard_low=%d@%d presses(stand=%d siege=%d bld=%d) withdraw=%d"
              % (arm, kind, outcome, max(last_step, decisions), own_bld,
                 enemy_bld, enemy_hp, army, prism_peak, prism_landed,
                 prism_presses, v["yard_low"], yard_low_step, standoff,
                 siege_yard, building, withdraw))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    covered = set(ARMS) <= set(verdicts)
    s1 = covered and sum(1 for v in verdicts.values()
                         if v["prism_peak"] >= 3) >= 2
    s2 = covered and any(0 <= v["yard_low"] < 900 for v in verdicts.values())
    x1 = covered and any(v["win"] for v in verdicts.values())
    x2 = covered and sum(1 for v in verdicts.values()
                         if 0 <= v["enemy_bld"] <= 5) >= 2
    x3 = covered and all(v["decisions"] >= 5900 or v["outcome"] in
                         ("win", "loss") for v in verdicts.values())
    print("%-52s %s" % ("S1 >=2 arms field >=3 Prism Tanks at once",
                        "PASS" if s1 else "FAIL"))
    print("%-52s %s" % ("S2 >=1 arm brings the yard below 900 HP",
                        "PASS" if s2 else "FAIL"))
    print("%-52s %s" % ("X1 at least one win", "PASS" if x1 else "FAIL"))
    print("%-52s %s" % ("X2 >=2 arms end with enemy_bld <= 5",
                        "PASS" if x2 else "FAIL"))
    print("%-52s %s" % ("X3 no silent stop", "PASS" if x3 else "FAIL"))
    print("X4 report %s"
          % {a: (v["win"], v["own_bld"], v["enemy_bld"], v["army"],
                 v["prism_peak"], v["yard_low"], v["decisions"])
             for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
