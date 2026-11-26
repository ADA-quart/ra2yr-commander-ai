"""r60 verdicts: does a push survive the value gate closing?

r59 (6000 decisions, 4 arms) fired withdraw-outmatched on 131 decisions in
env1 while the siege route was live: route walked 119 -> 94 -> 66 and was then
pulled back to 155 by step 1450, yard still at hp 1000 after 124 presses, and
re-marched twice more.  The recall sat above the attack rules, so once the
value gate shut the siege could never press again and the army walked home by
construction.  r60 moves it below every attack rule.

Pre-registered (AIDifficulty=0, arctic_circle, HSJJ_SIEGE=1):
  W1 withdraw-outmatched <= 10 decisions per arm       (was 131 in env1)
  W2 >=2 arms press the yard at ground route <= 20     (contact, r58: 18)
  W3 >=1 arm presses the yard below 900 HP (contact deals damage)
  X1 >=1 win (terminal kind=2 or enemy_bld 0)
  X2 >=2 arms end with enemy_bld <= 5
  X3 no silent stop: >=5900 decisions or a logged episode end
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RUN = sys.argv[1] if len(sys.argv) > 1 else "r60"
ARMS = sys.argv[2:] or ["env1", "env2", "env5", "env7"]

TERM = re.compile(r"DAGGER_TERMINAL step=(\d+) frame=\S+ kind=(\d+) "
                  r"verdict=(\w+)")
OUT = re.compile(r"DAGGER_OUTCOME verdict=(\S+) decisions=(\d+)")
DEF = re.compile(
    r"DAGGER_DEF step=(\d+) bld=(\d+) enemy=(\d+) enemy_bld=(\d+) "
    r"enemy_bld_hp=(\d+) enemy_yard=(\d+) .*?army=(\d+) .*?"
    r"atk_val=(\d+)")
ATK = re.compile(r"DAGGER_ATK step=(\d+) .*?hp=(\d+) bld=(\d+) "
                 r"tname=(\S+)")
PATH = re.compile(r"-p(\d+)")
REASONS = re.compile(r"DAGGER_REASONS (.*)$")


def main() -> int:
    verdicts: dict[str, dict] = {}
    for arm in ARMS:
        log = AI / "runs" / ("%s_%s.out.log" % (RUN, arm))
        if not log.exists():
            print("%s MISSING" % arm)
            continue
        kind, term_step, outcome, decisions = -1, -1, "-", 0
        last_def = None
        yard_hp: list[int] = []
        route: list[int] = []
        downs = 0
        worst_drop = 0
        bld_drops = 0
        prev_hp = None
        prev_bld = None
        withdraw = 0
        for line in log.read_text(errors="replace").splitlines():
            m = TERM.search(line)
            if m:
                term_step, kind = int(m.group(1)), int(m.group(2))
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
            m = DEF.search(line)
            if m:
                last_def = tuple(int(x) for x in m.groups())
                hp, bld = last_def[4], last_def[3]
                if prev_hp is not None and hp < prev_hp:
                    worst_drop = max(worst_drop, prev_hp - hp)
                    downs += 1
                if prev_bld is not None and bld < prev_bld:
                    bld_drops += max(bld_drops, prev_bld - bld)
                prev_hp, prev_bld = hp, bld
                continue
            m = ATK.search(line)
            if m and int(m.group(3)) == 1 and "construction_yard" in \
                    m.group(4):
                yard_hp.append(int(m.group(2)))
                p = PATH.search(line)
                if p:
                    route.append(int(p.group(1)))
        own_bld = last_def[1] if last_def else -1
        enemy_bld = last_def[3] if last_def else -1
        enemy_hp = last_def[4] if last_def else -1
        army = last_def[6] if last_def else -1
        last_step = last_def[0] if last_def else 0
        win = kind == 2 or enemy_bld == 0
        v = dict(win=win, kind=kind, outcome=outcome, decisions=decisions,
                 last_step=last_step, own_bld=own_bld, enemy_bld=enemy_bld,
                 enemy_hp=enemy_hp, army=army,
                 yard_low=min(yard_hp) if yard_hp else -1,
                 route_min=min(route) if route else -1,
                 route_last=route[-1] if route else -1,
                 presses=len(route), withdraw=withdraw,
                 hp_drops=downs, worst_drop=worst_drop,
                 bld_drops=bld_drops)
        verdicts[arm] = v
        print("%s kind=%d outcome=%s steps=%d own_bld=%d enemy_bld=%d "
              "enemy_hp=%d army=%d yard_low=%s route=%s->%s presses=%d "
              "withdraw=%d hp_drops=%d worst=%d bld_drops=%d"
              % (arm, kind, outcome, max(last_step, decisions), own_bld,
                 enemy_bld, enemy_hp, army, v["yard_low"], v["route_min"],
                 v["route_last"], v["presses"], withdraw, downs, worst_drop,
                 bld_drops))

    print("\n==== criteria ====")
    if not verdicts:
        print("no logs")
        return 1
    covered = set(ARMS) <= set(verdicts)
    w1 = covered and all(v["withdraw"] <= 10 for v in verdicts.values())
    w2 = covered and sum(1 for v in verdicts.values()
                         if 0 <= v["route_min"] <= 20) >= 2
    # ``enemy_bld`` counts *visible* structures, so a sample where our army
    # walks away from their base reads as a destroyed building.  The yard's own
    # object HP is the unambiguous one: r58 took it 1000 -> 821, r59 pressed it
    # 20 times and never moved it off 1000.
    w3 = covered and any(0 <= v["yard_low"] <= 900 for v in verdicts.values())
    x1 = covered and any(v["win"] for v in verdicts.values())
    x2 = covered and sum(1 for v in verdicts.values()
                         if 0 <= v["enemy_bld"] <= 5) >= 2
    x3 = covered and all(v["decisions"] >= 5900 or v["outcome"] in
                         ("win", "loss") for v in verdicts.values())
    print("%-46s %s" % ("W1 withdraw-outmatched <= 10 per arm",
                        "PASS" if w1 else "FAIL"))
    print("%-46s %s" % ("W2 >=2 arms reach yard route <= 20",
                        "PASS" if w2 else "FAIL"))
    print("%-46s %s" % ("W3 >=1 arm moves the yard below 900 HP",
                        "PASS" if w3 else "FAIL"))
    print("%-46s %s" % ("X1 at least one win", "PASS" if x1 else "FAIL"))
    print("%-46s %s" % ("X2 >=2 arms end with enemy_bld <= 5",
                        "PASS" if x2 else "FAIL"))
    print("%-46s %s" % ("X3 no silent stop", "PASS" if x3 else "FAIL"))
    print("X4 report %s"
          % {a: (v["win"], v["own_bld"], v["enemy_bld"], v["army"],
                 v["decisions"]) for a, v in verdicts.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
