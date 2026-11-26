"""target13 readout: criteria 123-130, one episode at a time.

Usage: python runs/_target13_judge.py [env3 env5 env1 env2]
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parent

STEP_RE = re.compile(r"step=(\d+)")
BLD_RE = re.compile(r"bld=\[(.*?)\]\s*$")
TERM_RE = re.compile(r"DAGGER_TERMINAL step=(\d+).*?verdict=(\w+)"
                     r".*?own_bld=(\d+)")
BAN_RE = re.compile(r"ADAPTER_BAN item=(.*?) cost=(\d+)")
DEF_COUNT_RE = re.compile(r"illegal=(\d+)")
DOGS_RE = re.compile(r"dogs=(\d+)")
MONEY_RE = re.compile(r"money=(\d+) mobile=(\d+)")
REASONS_RE = re.compile(r"DAGGER_REASONS (.*)")
DEF_HP_RE = re.compile(r"enemy_bld=(\d+) enemy_bld_hp=(\d+)")
ARMY_RE = re.compile(r" army=(\d+) army_near=(\d+)")
PRESS_RE = re.compile(r"DAGGER_PRESS step=\d+ item=(.*?) cost=")
STEP_ITEM_RE = re.compile(r"DAGGER_PRESS step=(\d+) item=(.*?) cost=")
# The siege chain (target22 #182-184): the two tech buildings and the tank they
# unlock.  [GAAIRC]/[GATECH] also show up as standing structures in `bld=`;
# [SREF] is a unit, so its press is the only trace of it.
CHAIN_NEEDLES = (("hq", "airforce command"), ("lab", "battle lab"),
                 ("prism", "prism tank"))
# target21 #177: the two dead-button families.  A forbidden section (engine
# CanBuild -> Unbuildable) and a rotor/wing purchase are both regressions of
# fixes already proven in target19/20, so they are counted by name here instead
# of eyeballing the press histogram.
FORBIDDEN_NAMES = ("Attack Dog", "Soviet Engineer", "Yuri Engineer", "Intruder")
AIR_NAMES = ("BlackHawk", "Hind", "Kirov", "Black Eagle", "Lasher", "Harpy",
             "Yak", "Soylinker", "Shogun", "Sea Scorpion")
# Per-episode outcome roll-up, printed once at the end of a batch read.
ROSTER = []
# Mirror of env/commander_teacher.py ATTACK_PRIZE_RATIO, for the trade readout.
ATTACK_PRIZE_RATIO = 0.5


def fields(line):
    """All ``key=value`` pairs on a log line, numeric where it parses."""
    out = {}
    for key, value in re.findall(r"\b([a-z_]+)=(\S+)", line):
        try:
            out[key] = int(value)
        except ValueError:
            try:
                out[key] = float(value)
            except ValueError:
                out[key] = value
    return out


def split_episodes(lines, tag="target13"):
    eps, cur = [], None
    for line in lines:
        if line.startswith("===== " + tag) and re.search(r"ep=\d+ diff=",
                                                         line):
            if cur is not None:
                eps.append(cur)
            cur = {"header": line.strip(), "lines": []}
        elif cur is not None:
            cur["lines"].append(line)
    if cur is not None:
        eps.append(cur)
    return eps


def names_at(prod_samples, limit):
    """bld names of the sample nearest ``limit`` from below (else first above)."""
    below = [s for s in prod_samples if s[0] <= limit]
    pick = below[-1] if below else (prod_samples[0] if prod_samples else None)
    return pick


def summarize(env, ep_no, ep):
    lines = ep["lines"]
    text = "".join(lines)
    prod, steps = [], set()
    defs = []
    last_money = None
    for line in lines:
        if line.startswith("DAGGER_PROD"):
            step = int(STEP_RE.search(line).group(1))
            m = BLD_RE.search(line)
            names = []
            if m:
                names = [n.strip().strip("'\"") for n in m.group(1).split(",")
                         if n.strip()]
            prod.append((step, names))
            steps.add(step)
        elif line.startswith("DAGGER_DEF"):
            step = int(STEP_RE.search(line).group(1))
            steps.add(step)
            hp = DEF_HP_RE.search(line)
            army = ARMY_RE.search(line)
            defs.append({
                "step": step,
                "enemy_bld": int(hp.group(1)) if hp else -1,
                "enemy_bld_hp": int(hp.group(2)) if hp else -1,
                "army": int(army.group(1)) if army else -1,
                "army_near": int(army.group(2)) if army else -1,
                "f": fields(line),
            })
        elif line.startswith("DAGGER_STATE"):
            steps.add(int(STEP_RE.search(line).group(1)))
            m = MONEY_RE.search(line)
            if m:
                last_money = (int(m.group(1)), int(m.group(2)))
    term = None
    for line in lines:
        m = TERM_RE.search(line)
        if m:
            term = (int(m.group(1)), m.group(2), int(m.group(3)))
    bans = []
    for line in lines:
        m = BAN_RE.search(line)
        if m and m.group(1) not in [b[0] for b in bans]:
            bans.append((m.group(1), int(m.group(2))))
    illegal = max([int(DEF_COUNT_RE.search(line).group(1))
                   for line in lines if "DAGGER_PROD" in line
                   and DEF_COUNT_RE.search(line)] or [0])
    dogs = max([int(DOGS_RE.search(line).group(1))
                for line in lines if "DAGGER_DEF" in line
                and DOGS_RE.search(line)] or [0])
    def_named = [s for s in prod
                 if any("pill box" in n.lower() or "sentry gun" in n.lower()
                        for n in s[1])]
    first_def = def_named[0][0] if def_named else None
    max_def = max([sum(1 for n in s[1]
                       if "pill box" in n.lower() or "sentry gun" in n.lower())
                   for s in prod] or [0])
    yards = [s[0] for s in prod
             if any("construction yard" in n.lower() for n in s[1])]
    wfs = [s[0] for s in prod
           if any("war factory" in n.lower() for n in s[1])]

    def status(limit):
        pick = names_at(prod, limit)
        if pick is None:
            return "no-sample"
        names = [n.lower() for n in pick[1]]
        def_pick = None
        below = [s for s in defs if s["step"] <= limit]
        if below:
            def_pick = below[-1]
        elif defs:
            def_pick = defs[0]
        extra = ""
        if def_pick is not None:
            extra = " | @%d army=%d near=%d ebld=%d ebld_hp=%d" % (
                def_pick["step"], def_pick["army"], def_pick["army_near"],
                def_pick["enemy_bld"], def_pick["enemy_bld_hp"])
        return ("step=%d bld=%d yard=%s wf=%s def=%d%s" % (
            pick[0], len(pick[1]),
            "Y" if any("construction yard" in n for n in names) else "N",
            "Y" if any("war factory" in n for n in names) else "N",
            sum(1 for n in names
                if "pill box" in n or "sentry gun" in n), extra))

    near_cells = re.findall(r":near=(\d+),(\d+)", text)
    presses = Counter(m.group(1).strip() for m in PRESS_RE.finditer(text))
    reasons = REASONS_RE.search(text)
    # ---- target21 #177-#181, all from the DAGGER_DEF series -----------------
    def_num = [d for d in defs if d["f"]]
    med = [float(d["f"].get("d_army_med", 0) or 0) for d in def_num]
    far = sum(1 for d in def_num
              if float(d["f"].get("d_army_med", 0) or 0) > 24
              or int(d["f"].get("committed", 0) or 0) == 1)
    atk_ok = sum(1 for d in def_num if int(d["f"].get("atk_ok", 0) or 0) == 1)
    near_max = max([d["army_near"] for d in def_num] or [-1])
    hp_drop, hp_drop_step = 0, None
    bld_drop = 0
    for prev, cur in zip(def_num, def_num[1:]):
        drop = prev["enemy_bld_hp"] - cur["enemy_bld_hp"]
        if drop > hp_drop:
            hp_drop, hp_drop_step = drop, cur["step"]
        bld_drop = max(bld_drop, prev["enemy_bld"] - cur["enemy_bld"])
    own_first_low = next(  # collapse, not the 5-building opening
        (d for d in def_num
         if int(d["f"].get("bld", 99)) < 8
         and max([int(x["f"].get("bld", 0)) for x in def_num
                  if x["step"] <= d["step"]] or [0]) >= 12), None)
    own_last = int(def_num[-1]["f"].get("bld", -1)) if def_num else -1
    ebld = [d["enemy_bld"] for d in def_num]
    press_bad = {n: c for n, c in presses.items()
                 if n in FORBIDDEN_NAMES
                 or any(a.lower() in n.lower() for a in AIR_NAMES)}
    dog_press_max = max([int(d["f"].get("dog_press", 0) or 0)
                         for d in def_num] or [0])
    chain = {}
    for key, needle in CHAIN_NEEDLES:
        hits = [int(s) for s, name in STEP_ITEM_RE.findall(text)
                if needle in name.lower()]
        stood = [st for st, names in prod
                 if any(needle in n.lower() for n in names)]
        chain[key] = {
            "press": len(hits),
            "first": hits[0] if hits else None,
            "last": hits[-1] if hits else None,
            "stood": stood[0] if stood else None,
        }
    print("--- %s ep%s  %s" % (env, ep_no, ep["header"]))
    print("    end=%s terminal=%s last_state=%s max_step=%d"
          % ("last-DAGGER line", term, last_money, max(steps) if steps else 0))
    print("    @1500: %s" % status(1500))
    print("    @2500: %s" % status(2500))
    print("    defense first=%s max=%d  yard_seen=%s..%s wf_seen=%s..%s"
          % (first_def, max_def,
             yards[0] if yards else "-", yards[-1] if yards else "-",
             wfs[0] if wfs else "-", wfs[-1] if wfs else "-"))
    print("    bans=%s illegal_max=%d dogs_max=%d harvest=%d "
          "dead=%d timeout=%d"
          % (bans, illegal, dogs, text.count("exec=HARVEST"),
             text.count("DAGGER_DEAD_INSTANCE"),
             text.count("DAGGER_OPENING_TIMEOUT")))
    print("    place near=%d far=%d cells=%s"
          % (len(near_cells), text.count(":far="),
             ",".join("%s,%s" % c for c in near_cells[:5]) or "-"))
    print("    presses=%s"
          % (", ".join("%s x%d" % (name, count)
                       for name, count in presses.most_common(8)) or "-"))
    if reasons:
        print("    reasons=%s" % reasons.group(1)[:300])
    print("    march d_army_med_max=%s far=%d/%d atk_ok=%d army_near_max=%d"
          % (("%.1f" % max(med)) if med else "-", far, len(def_num),
             atk_ok, near_max))
    # ---- target23 #187-#189: the pocket rule, and what it costs -------------
    # ``atk_ok`` is the old global gate waving the army out; ``strike`` is the
    # same decision after the local test.  The gap is the refusal that is
    # supposed to keep 29 units alive, and strike==0 everywhere is the target17
    # turtle coming back, so both directions are read.
    strike_n = sum(1 for d in def_num if int(d["f"].get("strike", 0) or 0) == 1)
    pmin = [int(d["f"].get("pocket_min", 0) or 0) for d in def_num]
    army_collapse, collapse_at = 0, None
    for prev, cur in zip(def_num, def_num[1:]):
        if cur["step"] - prev["step"] > 200 or prev["army"] < 0:
            continue
        if prev["army"] - cur["army"] > army_collapse:
            army_collapse, collapse_at = prev["army"] - cur["army"], cur["step"]
    army_max = max([d["army"] for d in def_num] or [-1])
    avt_m = re.search(r"attack-visible-target=(\d+)",
                      reasons.group(1)) if reasons else None
    avt = int(avt_m.group(1)) if avt_m else 0
    props_n = [int(d["f"].get("props", 0) or 0) for d in def_num]
    tgts = [str(d["f"].get("tgt", "-")) for d in def_num
            if str(d["f"].get("tgt", "-")) != "-"]
    tfirst = Counter(str(d["f"].get("tfirst", "-")).split(":")[0]
                     for d in def_num)
    print("    pocket strike=%d/%d vs atk_ok=%d pocket_min_max=%s props_max=%d"
          " | army max=%d collapse=%d@%s attack_visible=%d"
          % (strike_n, len(def_num), atk_ok,
             max(pmin) if pmin else "-",
             max(props_n) if props_n else 0, army_max, army_collapse,
             collapse_at if collapse_at is not None else "-", avt))
    # What the army is actually pointed at, and what the priority list offers
    # first -- a Cost<200 object here is the junk hole still being open.
    # The trade is prize against pocket: target24 offered 1400 of harvester for
    # a 15350 pocket, and paid 42 of 52 units for it.
    trades = []
    for token in tgts:
        parts = token.split(":")
        if len(parts) == 3:
            try:
                trades.append(int(parts[1]) / max(int(parts[2]), 1))
            except ValueError:
                pass
    print("    targets chosen=%s first=%s | trade_min=%s bad_trade=%d/%d"
          % (Counter(t.split(":")[0] for t in tgts).most_common(5) or "-",
             tfirst.most_common(5),
             "%.2f" % min(trades) if trades else "-",
             sum(1 for t in trades if t < ATTACK_PRIZE_RATIO), len(trades)))
    print("    siege ebld=%s drop=%d hp_drop_max=%s@%s enemy_yard_last=%s"
          % ("%d->%d" % (ebld[0], ebld[-1]) if ebld else "-", bld_drop,
             hp_drop or 0, hp_drop_step if hp_drop_step is not None else "-",
             def_num[-1]["f"].get("enemy_yard", "-") if def_num else "-"))
    print("    own bld first<8=%s%s last=%d | dog_press_max=%d bad_press=%s"
          % (own_first_low["step"] if own_first_low else "-",
             (" (army=%d near=%d)" % (own_first_low["army"],
                                      own_first_low["army_near"])
              if own_first_low else ""),
             own_last, dog_press_max, press_bad or "-"))
    print("    chain %s" % " | ".join(
        "%s=press%d first=%s stood=%s"
        % (key, chain[key]["press"], chain[key]["first"],
           chain[key]["stood"])
        for key, _ in CHAIN_NEEDLES))
    ROSTER.append({
        "env": env, "ep": ep_no, "term": term, "far": far,
        "samples": len(def_num), "hp_drop": hp_drop, "bld_drop": bld_drop,
        "collapse": own_first_low["step"] if own_first_low else None,
        "strike": strike_n, "atk_ok": atk_ok,
        "bad_trade": sum(1 for t in trades if t < ATTACK_PRIZE_RATIO),
        "chosen": len(trades),
        "trade_min": min(trades) if trades else None,
        "bld_last": own_last,
        "army_max": army_max, "army_collapse": army_collapse, "avt": avt,
        "bad_press": press_bad, "dog_press": dog_press_max,
        "chain": chain,
        "horizon": max([term[0] if term else 0]
                       + [d["step"] for d in def_num]
                       + [max(steps) if steps else 0]),
    })


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag = "target13"
    for arg in sys.argv[1:]:
        if arg.startswith("--tag="):
            tag = arg.split("=", 1)[1]
    envs = args or ["env3", "env5", "env1", "env2"]
    for env in envs:
        path = RUNS / ("dagger_%s_%s.out.log" % (tag, env))
        if not path.exists():
            print("--- %s NO_LOG %s" % (env, path))
            continue
        eps = split_episodes(path.read_text(errors="replace").splitlines(True),
                             tag)
        if not eps:
            print("--- %s EMPTY" % env)
            continue
        for index, ep in enumerate(eps, 1):
            summarize(env, index, ep)
    # #180 roll-up: verdicts and horizons, plus any #177 dead-button regression.
    wins = [r for r in ROSTER if r["term"] and r["term"][1] == "win"]
    print("\n=== %s roll-up: eps=%d wins=%d term=%s >=3000=%d >=6000=%d"
          % (tag, len(ROSTER), len(wins),
             sorted({r["term"][1] for r in ROSTER if r["term"]}),
             sum(1 for r in ROSTER if r["horizon"] >= 3000),
             sum(1 for r in ROSTER if r["horizon"] >= 6000)))
    print("=== #179 building damage: hp_drop_max=%s bld_drop_max=%d"
          % (max([r["hp_drop"] for r in ROSTER] or [0]),
             max([r["bld_drop"] for r in ROSTER] or [0])))
    print("=== #177 regressions: bad_press=%s dog_press_max=%d"
          % ([{k: v for k, v in r["bad_press"].items()} for r in ROSTER
              if r["bad_press"]] or "-",
             max([r["dog_press"] for r in ROSTER] or [0])))
    # #182-184: did the siege chain get built at all, and did the tank land.
    def _pressed(key):
        return sum(1 for r in ROSTER if r["chain"][key]["press"])

    def _stood(key):
        return sum(1 for r in ROSTER if r["chain"][key]["stood"] is not None)

    print("=== #182-184 chain eps=%d pressed hq=%d lab=%d prism=%d | stood "
          "hq=%d lab=%d | prism_first=%s hq_press_max=%d"
          % (len(ROSTER), _pressed("hq"), _pressed("lab"), _pressed("prism"),
             _stood("hq"), _stood("lab"),
             sorted({r["chain"]["prism"]["first"] for r in ROSTER
                     if r["chain"]["prism"]["first"] is not None}),
             max([r["chain"]["hq"]["press"] for r in ROSTER] or [0])))
    # #187-#189: did refusing the unwinnable pocket save the army, and did the
    # winnable ones still get attacked.
    print("=== #187-189 pocket: strike=%d/%d samples (atk_ok=%d) eps_with_"
          "strike=%d | army_collapse_max=%d@%s | attack_visible=%d | "
          "army_max=%s"
          % (sum(r["strike"] for r in ROSTER),
             sum(r["samples"] for r in ROSTER),
             sum(r["atk_ok"] for r in ROSTER),
             sum(1 for r in ROSTER if r["strike"]),
             max([r["army_collapse"] for r in ROSTER] or [0]),
             next((r["env"] for r in ROSTER
                   if r["army_collapse"]
                   == max([x["army_collapse"] for x in ROSTER] or [0])), "-"),
             sum(r["avt"] for r in ROSTER),
             sorted({r["army_max"] for r in ROSTER}, reverse=True)[:4]))
    # #198: the trade floor.  Every chosen attack must be worth at least half
    # what it answers with (target24 paid 42 of 52 units for a 1400 harvester
    # sitting in a 14200 pocket), and refusing must translate into survival.
    trades_all = [r["chosen"] for r in ROSTER]
    print("=== #198 trades: bad=%d/%d eps_with_bad=%d trade_min=%s | bld_last"
          "=%s alive_ge_12=%d/%d"
          % (sum(r["bad_trade"] for r in ROSTER), sum(trades_all),
             sum(1 for r in ROSTER if r["bad_trade"]),
             min([r["trade_min"] for r in ROSTER
                  if r["trade_min"] is not None] or ["-"]),
             sorted({r["bld_last"] for r in ROSTER}),
             sum(1 for r in ROSTER if r["bld_last"] >= 12), len(ROSTER)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
