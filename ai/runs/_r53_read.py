"""r53 verdicts: can the army touch the enemy base at all?

W1 is the mechanism r52 never produced -- an ATTACK whose target is a
construction yard plus an actual drop in enemy_bld_hp.  The rest are survival
checks against each arm's own r52 run.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r53"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]
SIEGE = {"env1", "env2"}
BASE_B2600 = {"env1": 14, "env2": 2, "env5": 1, "env7": 4}

DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+)")
ATK = re.compile(
    r"DAGGER_ATK step=(\d+) slot=(-?\d+) cell=(\S+|\([^)]*\)) hp=(\d+) "
    r"bld=(-?\d+) tname=(\S+)")
STEP = re.compile(r"^DAGGER_\w+ step=(\d+)")
END = re.compile(r"^DAGGER_(?:TERMINAL|RESTART|OUTCOME) ")
OUTCOME = re.compile(r"^DAGGER_OUTCOME (verdict=\S+ decisions=\d+)")
WIN = re.compile(r"verdict=win")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        bld_at: list[tuple[int, int]] = []
        hp_series: list[tuple[int, int]] = []
        yard_hits: list[tuple[int, str]] = []
        first_bld_hit: tuple[int, str, str] | None = None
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
                bld_at.append((int(m.group(1)), int(m.group(2))))
                hp_series.append((int(m.group(1)), int(m.group(5))))
                continue
            m = ATK.search(line)
            if m and m.group(5) == "1":
                if first_bld_hit is None:
                    first_bld_hit = (int(m.group(1)), m.group(6),
                                     m.group(3))
                if "construction" in m.group(6).lower():
                    yard_hits.append((int(m.group(1)), m.group(6)))

        drops = [(s, hp) for i, (s, hp) in enumerate(hp_series)
                 if i and hp < hp_series[i - 1][1]]
        b2600 = next((n for s, n in reversed(bld_at) if s <= 2600), -1)
        b_final = bld_at[-1][1] if bld_at else -1
        verdicts[arm] = dict(
            siege=arm in SIEGE, b2600=b2600, b_final=b_final,
            last=last_step, ended=ended, outcome=outcome,
            yard_hits=yard_hits, first_bld=first_bld_hit, drops=drops,
            win=bool(WIN.search(outcome)),
            hp_first=hp_series[0][1] if hp_series else -1,
            hp_last=hp_series[-1][1] if hp_series else -1)
        print("%s %-7s bld@2600=%d bld_final=%d last=%d ended=%s "
              "bld_hp %d->%d drops=%d yard_hits=%d"
              % (arm, "siege" if arm in SIEGE else "control", b2600,
                 b_final, last_step, ended, verdicts[arm]["hp_first"],
                 verdicts[arm]["hp_last"], len(drops), len(yard_hits)))
        if first_bld_hit:
            print("   first structure attack step=%d tname=%s cell=%s"
                  % first_bld_hit)
        for step, name in yard_hits[:4]:
            print("   YARD step=%d %s" % (step, name))
        for step, hp in drops[:4]:
            print("   DROP step=%d enemy_bld_hp=%d" % (step, hp))
        print("   %s" % (outcome or "no outcome line"))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    w1 = any(v["siege"] and v["yard_hits"] and v["drops"]
             for v in verdicts.values())
    w2 = sum(1 for v in verdicts.values() if v["last"] >= 4000) >= 2
    w3 = sum(1 for a, v in verdicts.items()
             if v["b2600"] >= BASE_B2600[a]) >= 2
    w4 = all(v["last"] >= 5900 or v["ended"] for v in verdicts.values())
    w5 = any(v["win"] for v in verdicts.values())
    print("%-46s %s" % ("W1 siege arm hits the yard and bld_hp falls",
                        "PASS" if w1 else "FAIL"))
    print("%-46s %s" % ("W2 >=2 arms alive at 4000", "PASS" if w2 else "FAIL"))
    print("%-46s %s" % ("W3 >=2 arms hold bld@2600 >= r52",
                        "PASS" if w3 else "FAIL"))
    print("%-46s %s" % ("W4 no silent stop", "PASS" if w4 else "FAIL"))
    print("%-46s %s" % ("W5 at least one win (reported)", "yes" if w5 else "no"))
    print("summary %s" % {a: (v["b2600"], v["b_final"], v["last"],
                              len(v["drops"]), len(v["yard_hits"]),
                              v["hp_first"], v["hp_last"])
                          for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
