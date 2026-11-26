"""r50 verdicts: two leaks, one fix each, every arm against its own r49 run.

FACTORY arms raise the war-factory ceiling when the bank is fat; ATTACK arms
stop the parity push that cost each of them ~20 units between 800 and 1200.
The state trajectory is read from DAGGER_DEF (bld / army / atk_val), the outcome
from DAGGER_OUTCOME, so "the army survived" is a number and not a story.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r50"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]

# r49 at the same point: (bld@1800, army@1000, army@1200, atk_val@1800,
#                          bld_final, last_step)
BASE = {"env1": (24, 3, 5, 16900, 1, 2469),
        "env2": (22, 22, 20, 16600, 3, 2531),
        "env5": (21, 6, 9, 5000, 22, 2599),
        "env7": (26, 26, 3, 15200, 1, 2081)}
MODE = {"env1": "attack", "env7": "attack",
        "env2": "factory", "env5": "factory"}
ATK_TARGET = {"env2": 20750, "env5": 6250}
AT_STEPS = (800, 1000, 1200, 1800)

DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+) enemy_yard=(\d+) enemy_near=(\d+) d_enemy_min=(\S+) "
    r"army=(\d+) army_near=(\d+) d_army_med=(\S+) .*atk_val=(\d+) "
    r"def_val=(\d+) atk_ok=(\d+) committed=(\d+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
OUTCOME = re.compile(r"^DAGGER_OUTCOME (verdict=\S+ decisions=\d+)")
ATK = re.compile(r"DAGGER_ATK step=(\d+).*tname=(\S+)")
AIR = ("kirov", "zep", "hornet", "blackhawk", "siege", "schp", "beag",
       "bplane", "spy", "orca")


def as_int(v: str) -> int:
    try:
        return int(float(v))
    except ValueError:
        return -1


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        samples: list[tuple] = []
        air = 0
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
            m = DEF.search(line)
            if m:
                samples.append((int(m.group(1)), int(m.group(2)),
                                int(m.group(9)), int(m.group(12)),
                                int(m.group(13)), int(m.group(14)),
                                int(m.group(15))))
                continue
            m = ATK.search(line)
            if m and any(k in m.group(2).lower() for k in AIR):
                air += 1

        def at(step: int) -> tuple:
            best = None
            for row in samples:
                if row[0] <= step:
                    best = row
            return best or (0, -1, -1, -1, -1, -1, -1)

        trail = {s: at(s) for s in AT_STEPS}
        final = samples[-1] if samples else (0, -1, -1, -1, -1, -1, -1)
        b1800 = trail[1800][1]
        a1000, a1200 = trail[1000][2], trail[1200][2]
        val1800 = trail[1800][3]
        standing = last_step >= 2500 and final[1] >= 15
        verdicts[arm] = dict(mode=MODE[arm], b1800=b1800, a1000=a1000,
                             a1200=a1200, val1800=val1800,
                             b_final=final[1], last=last_step, ended=ended,
                             standing=standing, air=air, outcome=outcome)
        print("%s mode=%s bld@800/1000/1200/1800=%d/%d/%d/%d "
              "army@800/1000/1200/1800=%d/%d/%d/%d atk_val@1800=%d "
              "bld_final=%d last=%d ended=%s air=%d"
              % (arm, MODE[arm],
                 trail[800][1], trail[1000][1], trail[1200][1], b1800,
                 trail[800][2], a1000, a1200, trail[1800][2], val1800,
                 final[1], last_step, ended, air))
        print("   r49 same points: bld@1800=%d army@1000=%d army@1200=%d "
              "atk_val@1800=%d bld_final=%d last=%d"
              % BASE[arm])
        print("   %s" % (outcome or "no outcome line"))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    q1 = all(verdicts[a]["a1200"] >= 15 for a in ("env1", "env7")
             if a in verdicts) and {"env1", "env7"} <= set(verdicts)
    q2 = all(verdicts[a]["val1800"] >= ATK_TARGET[a]
             for a in ("env2", "env5") if a in verdicts) and \
        {"env2", "env5"} <= set(verdicts)
    q3 = sum(1 for v in verdicts.values() if v["standing"]) >= 2
    q4 = all(verdicts[a]["b1800"] >= BASE[a][0] for a in verdicts) and \
        set(ARMS) <= set(verdicts)
    p7 = all(v["last"] >= 2500 or v["ended"] for v in verdicts.values())
    print("%-46s %s" % ("Q1 attack arms keep >=15 mobile @1200",
                        "PASS" if q1 else "FAIL"))
    print("%-46s %s" % ("Q2 factory arms >=1.25x r49 army value @1800",
                        "PASS" if q2 else "FAIL"))
    print("%-46s %s" % ("Q3 >=2 arms standing at 2600", "PASS" if q3 else "FAIL"))
    print("%-46s %s" % ("Q4 structures @1800 not below r49", "PASS" if q4 else "FAIL"))
    print("%-46s %s" % ("P7 no silent stop", "PASS" if p7 else "FAIL"))
    print("summary %s" % {a: (v["b1800"], v["a1200"], v["val1800"],
                              v["b_final"], v["last"], v["standing"])
                          for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
