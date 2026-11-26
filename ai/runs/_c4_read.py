"""Offline read of a PPO batch: outcome table + the passivity slope + reward split.

Why this exists instead of grepping the logs by eye: verdict #230 is a claim about
the *slope* of the ATTACK share across episodes (does the policy drift toward not
fighting?), and a slope read off six hand-copied numbers is how tonight's earlier
"0 wins means no capacity" readings went wrong.  This prints the same statistic for
every arm, per condition, plus the return decomposition (terminal -1.0 vs the
accumulated shaping) that says whether the outcome is even a visible term.

Read-only: it parses runs/*.out.log, never the engine, never a checkpoint.

Usage:
    python runs/_c4_read.py                 # ppo_c4 arms, grouped by gamma
    python runs/_c4_read.py 'ppo_c3*_env*'  # any tag/glob
"""
from __future__ import annotations

import ast
import glob
import re
import sys

OUTCOME = re.compile(r"^PPO_EPISODE ep=(\d+) outcome=(\w+) reward=(-?[\d.]+) dec=(\d+)")
MODES = re.compile(r"modes=(\{[^}]*\})")
GAMMA = re.compile(r"gamma=([0-9.]+)")
SCALE = re.compile(r"combat_scale=([0-9.]+)")


def arms(pattern: str):
    # The batch logs are runs/ppo_<tag>_<inst>....out.log, so the caller's
    # pattern starts after that prefix; the leading * keeps 'c3_env2*' working
    # for tags that already carry the ppo_ name (ppo_ppo_c3_env2.out.log).
    for path in sorted(glob.glob("runs/*ppo_%s.out.log" % pattern)):
        text = open(path, encoding="utf-8", errors="replace").read()
        head = text.split("\n", 1)[0]
        gm = GAMMA.search(head)
        sm = SCALE.search(head)
        cond = "g%s" % (gm.group(1) if gm else "?")
        if sm:
            cond += "/s%s" % sm.group(1)
        ep = []
        for line in text.splitlines():
            m = OUTCOME.match(line)
            if not m:
                continue
            mm = MODES.search(line)
            modes = ast.literal_eval(mm.group(1)) if mm else {}
            tot = sum(modes.values()) or 1
            ep.append({
                "ep": int(m.group(1)), "outcome": m.group(2),
                "reward": float(m.group(3)), "dec": int(m.group(4)),
                "attack": modes.get("ATTACK", 0) / tot * 100.0,
                "noop": modes.get("NOOP", 0) / tot * 100.0,
                "build": modes.get("BUILD", 0) / tot * 100.0,
            })
        yield path.split("ppo_")[-1].replace(".out.log", ""), cond, ep


def slope(xs):
    """Least-squares slope over episode index; None when <3 points."""
    n = len(xs)
    if n < 3:
        return None
    xm = (n - 1) / 2.0
    ym = sum(xs) / n
    den = sum((i - xm) ** 2 for i in range(n)) or 1.0
    return sum((i - xm) * (xs[i] - ym) for i in range(n)) / den


def main() -> int:
    pat = sys.argv[1] if len(sys.argv) > 1 else "c4_*"
    groups = {}
    print("%-22s %3s %6s %6s %7s %7s %7s" %
          ("arm", "ep", "dec", "outcome", "ATTACK%", "NOOP%", "BUILD%"))
    for name, cond, ep in arms(pat):
        groups.setdefault(cond, []).append((name, ep))
        for i, e in enumerate(ep):
            print("%-22s %3d %6d %6s %7.1f %7.1f %7.1f" %
                  (name, e["ep"], e["dec"], e["outcome"], e["attack"],
                   e["noop"], e["build"]))
        if ep:
            wins = sum(1 for e in ep if e["outcome"] == "win")
            sa = slope([e["attack"] for e in ep])
            sn = slope([e["noop"] for e in ep])
            first3 = [e["attack"] for e in ep[:3]]
            last3 = [e["attack"] for e in ep[-3:]]
            print("%-22s  wins=%d/%d  ATTACK slope=%s pp/ep  first3=%.1f last3=%.1f"
                  % (name + " SUM", wins, len(ep),
                     "n/a" if sa is None else "%+.2f" % sa,
                     sum(first3) / len(first3), sum(last3) / len(last3)))
            print("%-22s  NOOP slope=%s pp/ep  mean reward=%.2f  mean dec=%.0f"
                  % ("", "n/a" if sn is None else "%+.2f" % sn,
                     sum(e["reward"] for e in ep) / len(ep),
                     sum(e["dec"] for e in ep) / len(ep)))
    print()
    for cond, lst in sorted(groups.items()):
        allep = [e for _, ep in lst for e in ep]
        if not allep:
            continue
        wins = sum(1 for e in allep if e["outcome"] == "win")
        ret = sum(e["reward"] for e in allep) / len(allep)
        print("CONDITION gamma=%s: arms=%d episodes=%d wins=%d  mean return=%.2f "
              "(outcome -1.0 => shaping %.2f, ratio %.1f:1)"
              % (cond, len(lst), len(allep), wins, ret, ret + 1.0,
                 abs(ret + 1.0)))
    print("#230 pass line: high-gamma arms ATTACK last3 >= first3 - 5.0 pp AND "
          "control slope <= -1.0 pp/ep (else gamma is not the driver).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
