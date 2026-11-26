"""r49 verdicts: did the air ring pull the raid out before the base fell?

r48 lost every arm at 1600-1800 with three Kirovs plus a Desolater on the base
while the mobile AA held inside a 16-cell ring.  This reader answers three
separate questions so the mechanism and the outcome never merge:

  P9  the raid targeted an aircraft while it was still away from home
      (DAGGER_ATK reason=attack-raider, tname is an aircraft, cmds>0)
  P4' structure presses that have a later HP sample rose (a press whose target
      died before the next 50-decision sample is *unmeasured*, not flat)
  P10 own structure count at decision 1800 (r48: 11/18/17/8)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r49"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
WINDOW = 300
AT_STEP = 1800

PRESS = re.compile(
    r"DAGGER_REPAIR step=(\d+).*group=(\w+) slot=(\d+) ptr=(0x[0-9a-f]+) "
    r"hp=(\d+) str=(\d+) money=(-?\d+) ok=(\w+) cmds=(\d+) why=([^\s]+)")
HPROW = re.compile(
    r"DAGGER_REPAIR_HP step=(\d+) money=(-?\d+) \[(.*)\]")
ROW = re.compile(
    r"\('(0x[0-9a-f]+)', (\d+), (\d+), (\d+), (-?\d+), (-?[\d.]+), ")
CODE = re.compile(
    r"DAGGER_REPAIR_CODE step=(\d+) press_step=(\d+) seq=(\d+) "
    r"state=(\d+) code=(\d+)")
ATK = re.compile(
    r"DAGGER_ATK step=(\d+) slot=(\d+) cell=(\([^)]*\)|None) hp=(\d+) "
    r"bld=(-?\d+) tname=(\S+) strike=(-?\d+) ok=(\w+) "
    r"cmds=(\d+) why=(\S+) reason=(\S+) army=(\d+)")
DEF = re.compile(r"DAGGER_DEF step=(\d+) bld=(\d+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
OUTCOME = re.compile(r"^DAGGER_OUTCOME (.*)")
GUARD = re.compile(r"DAGGER_GUARD step=(\d+) .*woffs=(\d+)")
MONEY = re.compile(r"DAGGER_(?:REPAIR_HP|STATE) step=\d+ money=(-?\d+)")

AIR = ("kirov", "zep", "hornet", "blackhawk", "siege", "schp", "beag",
       "bplane", "spy", "orca")


def is_air(name: str) -> bool:
    low = name.lower()
    return any(k in low for k in AIR)


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        presses: list[dict] = []
        rows: dict[str, list[tuple[int, int, int]]] = {}
        code_by_press: dict[int, tuple[int, int]] = {}
        money_samples: list[int] = []
        bld_at: list[tuple[int, int]] = []
        air_hits: list[tuple[int, str, int, str, int]] = []
        woffs = 0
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
            m = MONEY.search(line)
            if m:
                money_samples.append(int(m.group(1)))
            m = GUARD.search(line)
            if m:
                woffs = max(woffs, int(m.group(2)))
            m = DEF.search(line)
            if m:
                bld_at.append((int(m.group(1)), int(m.group(2))))
                continue
            m = ATK.search(line)
            if m:
                if m.group(11) == "attack-raider" and is_air(m.group(6)):
                    air_hits.append((int(m.group(1)), m.group(6),
                                     int(m.group(4)), m.group(3),
                                     int(m.group(9))))
                continue
            m = HPROW.search(line)
            if m:
                step = int(m.group(1))
                money = int(m.group(2))
                for rr in ROW.finditer("[" + m.group(3) + "]"):
                    rows.setdefault(rr.group(1), []).append(
                        (step, int(rr.group(3)), money))
                continue
            m = PRESS.search(line)
            if m:
                presses.append(dict(
                    step=int(m.group(1)), group=m.group(2),
                    slot=int(m.group(3)), ptr=m.group(4),
                    hp=int(m.group(5)), str0=int(m.group(6)),
                    money=int(m.group(7)), ok=m.group(8) == "True",
                    why=m.group(10)))
                continue
            m = CODE.search(line)
            if m:
                code_by_press[int(m.group(2))] = (int(m.group(4)),
                                                  int(m.group(5)))

        bld = [p for p in presses if p["why"] == "repair-building"]
        measured = risers = 0
        for p in bld:
            pts = [r for r in (rows.get(p["ptr"]) or [])
                   if p["step"] <= r[0] <= p["step"] + WINDOW]
            if not pts:
                print("%s step=%d %s hp %d/%d UNMEASURED (target died before "
                      "the next 50-decision sample)"
                      % (arm, p["step"], p["ptr"], p["hp"], p["str0"]))
                continue
            measured += 1
            best = max(r[1] for r in pts)
            hit = best > p["hp"]
            risers += int(hit)
            print("%s step=%d %s hp %d/%d -> %d %s money %d->%d"
                  % (arm, p["step"], p["ptr"], p["hp"], p["str0"], best,
                     "RISE" if hit else "flat", p["money"], pts[-1][2]))

        landed = [code_by_press[p["step"]] for p in bld
                  if p["step"] in code_by_press]
        all_landed = bool(landed) and all(s == 2 and c == 0
                                          for s, c in landed)
        ratio = (risers / measured) if measured else 0.0
        bld_near = [n for s, n in bld_at if s <= AT_STEP]
        bld_1800 = bld_near[-1] if bld_near else -1
        bld_final = bld_at[-1][1] if bld_at else -1
        verdicts[arm] = dict(
            presses=len(bld), measured=measured, risers=risers,
            ratio=round(ratio, 2), landed=all_landed,
            air=len(air_hits), air_first=air_hits[:3],
            bld_1800=bld_1800, bld_final=bld_final,
            last_step=last_step, ended=ended, woffs=woffs,
            min_money=min(money_samples) if money_samples else -1,
            outcome=outcome)
        print("%s presses=%d measured=%d rises=%d ratio=%.2f landed=%s "
              "air_raids=%d bld1800=%d bld_final=%d last=%d ended=%s woffs=%d "
              "min_money=%d"
              % (arm, len(bld), measured, risers, ratio, all_landed,
                 len(air_hits), bld_1800, bld_final, last_step, ended, woffs,
                 verdicts[arm]["min_money"]))
        for step, name, hp, cell, cmds in air_hits[:6]:
            print("   AIR %s step=%d tname=%s hp=%d cell=%s cmds=%d"
                  % (arm, step, name, hp, cell, cmds))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    p9 = sum(1 for v in verdicts.values() if v["air"] > 0) >= 2
    p4 = sum(1 for v in verdicts.values()
             if v["measured"] >= 3 and v["ratio"] >= 0.5
             and v["landed"]) >= 2
    p10 = sum(1 for v in verdicts.values()
              if v["bld_1800"] >= 12) >= 2
    p7 = all(v["last_step"] >= 2500 or v["ended"] for v in verdicts.values())
    print("%-42s %s" % ("P9 >=2 arms raided an aircraft early",
                        "PASS" if p9 else "FAIL"))
    print("%-42s %s" % ("P4' >=2 arms heal measured presses",
                        "PASS" if p4 else "FAIL"))
    print("%-42s %s" % ("P10 >=2 arms hold >=12 structures @1800",
                        "PASS" if p10 else "FAIL"))
    print("%-42s %s" % ("P7 no silent stop", "PASS" if p7 else "FAIL"))
    print("summary %s" % {a: (v["measured"], v["risers"], v["air"],
                              v["bld_1800"], v["bld_final"], v["last_step"])
                          for a, v in verdicts.items()})
    print("outcome %s" % {a: v["outcome"] for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
