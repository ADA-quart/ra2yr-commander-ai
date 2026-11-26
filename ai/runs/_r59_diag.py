"""Offline read of r59: where each arm's army went and when econ died."""
import re
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent


def num(line, key, default="-"):
    m = re.search(r"\b%s=(\S+)" % key, line)
    return m.group(1) if m else default


for env in ("env1", "env2", "env5", "env7"):
    log = RUNS / ("r59_%s.out.log" % env)
    if not log.exists():
        print("%s MISSING" % env)
        continue
    print("=" * 78)
    print(env)
    last_def = None
    defs = []
    atks = []
    term = []
    for line in log.open("r", encoding="utf-8", errors="replace"):
        if line.startswith("DAGGER_DEF "):
            last_def = line.rstrip()
            defs.append(last_def)
        elif line.startswith("DAGGER_ATK "):
            atks.append(line.rstrip())
        elif line.startswith("DAGGER_TERMINAL"):
            term.append(line.rstrip())
    # DEF sample every ~500 steps
    seen = set()
    print("-- timeline (every ~500 steps)")
    for line in defs:
        step = int(num(line, "step", 0))
        bucket = step // 500
        if bucket in seen:
            continue
        seen.add(bucket)
        print("  s%-5d bld=%-3s ebl=%-3s ehp=%-6s army=%-3s dmed=%-6s "
              "atk=%-6s def=%-6s ok=%-2s com=%-2s pocket=%-6s strike=%-2s "
              "dmin=%-5s" % (
                  step, num(line, "bld"), num(line, "enemy_bld"),
                  num(line, "enemy_bld_hp"), num(line, "army"),
                  num(line, "d_army_med"), num(line, "atk_val"),
                  num(line, "def_val"), num(line, "atk_ok"),
                  num(line, "committed"), num(line, "pocket_min"),
                  num(line, "strike"), num(line, "d_enemy_min")))
    print("-- attack presses (first of each reason block)")
    prev_reason = None
    for line in atks:
        reason = num(line, "reason")
        why = num(line, "why")
        if reason == prev_reason and "reason=" not in line:
            continue
        if reason == prev_reason:
            continue
        prev_reason = reason
        print("  s%-5s slot=%-4s bld=%-2s tgt=%-24s why=%-28s reason=%-14s "
              "cmds=%-2s army=%s" % (
                  num(line, "step"), num(line, "slot"), num(line, "bld"),
                  num(line, "tname"), why, reason, num(line, "cmds"),
                  num(line, "army")))
    print("-- terminal")
    for line in term:
        print("  " + line)
