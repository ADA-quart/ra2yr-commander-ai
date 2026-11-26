"""r46 verdicts: the wrench press must move the structure's HP.

Each DAGGER_REPAIR press names one pointer; DAGGER_REPAIR_HP samples the same
pointer (HP and cash) every 50 decisions.  A press is credited only when that
pointer's HP is strictly higher somewhere inside the 300-decision window, and
the landing ladder is printed separately (state/code per press) so "the command
landed" and "the repair ran" never merge into one claim.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r46"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
WINDOW = 300

PRESS = re.compile(
    r"DAGGER_REPAIR step=(\d+).*group=(\w+) slot=(\d+) ptr=(0x[0-9a-f]+) "
    r"hp=(\d+) str=(\d+) money=(-?\d+) ok=(\w+) cmds=(\d+) why=([^\s]+)")
HPROW = re.compile(
    r"DAGGER_REPAIR_HP step=(\d+) money=(-?\d+) \[(.*)\]")
# A structure row carries no cell (last column is ``None``), so the cell part
# must be optional -- matching only the (x, y) form silently dropped every
# building sample and made every press look flat.
ROW = re.compile(
    r"\('(0x[0-9a-f]+)', (\d+), (\d+), (\d+), (-?\d+), (-?[\d.]+), ")
CODE = re.compile(
    r"DAGGER_REPAIR_CODE step=(\d+) press_step=(\d+) seq=(\d+) "
    r"state=(\d+) code=(\d+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
GUARD = re.compile(r"DAGGER_GUARD step=(\d+) .*woffs=(\d+)")
MONEY = re.compile(r"DAGGER_(?:REPAIR_HP|STATE) step=\d+ money=(-?\d+)")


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
        woffs = 0
        last_step = 0
        ended = False
        for line in log.read_text(errors="replace").splitlines():
            m = STEP.search(line)
            if m:
                last_step = max(last_step, int(m.group(1)))
            if END.match(line):
                ended = True
            m = MONEY.search(line)
            if m:
                money_samples.append(int(m.group(1)))
            m = GUARD.search(line)
            if m:
                woffs = max(woffs, int(m.group(2)))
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
        rises = 0
        cash_evidence = 0
        for p in bld:
            pts = [r for r in (rows.get(p["ptr"]) or [])
                   if p["step"] <= r[0] <= p["step"] + WINDOW]
            best = max((r[1] for r in pts), default=p["hp"])
            hit = best > p["hp"]
            rises += int(hit)
            last_money = pts[-1][2] if pts else p["money"]
            cash_down = last_money < p["money"]
            if hit and cash_down:
                cash_evidence += 1
            land = code_by_press.get(p["step"], (-1, -1))
            print("%s step=%d %s hp %d/%d -> %d %s money %d->%d %s "
                  "state/code=%s"
                  % (arm, p["step"], p["ptr"], p["hp"], p["str0"], best,
                     "RISE" if hit else "flat", p["money"], last_money,
                     "down" if cash_down else "up", land))

        landed = [code_by_press[p["step"]] for p in bld
                  if p["step"] in code_by_press]
        all_landed = bool(landed) and all(s == 2 and c == 0
                                          for s, c in landed)
        ratio = (rises / len(bld)) if bld else 0.0
        qualify = len(bld) >= 3 and ratio >= 0.5 and all_landed
        verdicts[arm] = dict(presses=len(bld), rises=rises, ratio=round(ratio, 2),
                             landed=all_landed, cash_evidence=cash_evidence,
                             qualify=qualify, last_step=last_step, ended=ended,
                             woffs=woffs,
                             min_money=min(money_samples) if money_samples else -1,
                             dry=sum(1 for x in money_samples if x <= 10))
        print("%s presses=%d rises=%d ratio=%.2f landed=%s woffs=%d "
              "min_money=%d dry_samples=%d"
              % (arm, len(bld), rises, ratio, all_landed, woffs,
                 verdicts[arm]["min_money"], verdicts[arm]["dry"]))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    p4 = sum(1 for v in verdicts.values() if v["qualify"]) >= 2
    p4b = sum(1 for v in verdicts.values()
              if v["qualify"] and v["cash_evidence"]) >= 2
    p7 = all(v["last_step"] >= 2500 or v["ended"] for v in verdicts.values())
    print("%-38s %s" % ("P4 >=2 arms heal a pressed structure", 
                        "PASS" if p4 else "FAIL"))
    print("%-38s %s" % ("P4b >=2 rising arms show cash falling",
                        "PASS" if p4b else "FAIL"))
    print("%-38s %s" % ("P7 no silent stop",
                        "PASS" if p7 else "FAIL"))
    print("summary %s" % {a: (v["presses"], v["rises"], v["qualify"],
                              v["last_step"], v["ended"])
                          for a, v in verdicts.items()})
    print("wrench_off %s" % {a: v["woffs"] for a, v in verdicts.items()})
    print("cash %s" % {a: (v["min_money"], v["dry"])
                       for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
