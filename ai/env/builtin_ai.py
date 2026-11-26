"""Reference table for the game's own AI rules.

Source: `game_ai1/INI/Game Options/AI/Extreme AI.ini`, section [AI] /
[Difficult].  That folder is an optional AI pack installed beside the game;
whether it ships on every retail disc is not verified here.  Those keys ARE
the built-in AI's build policy:

    BuildConst    =GACNST,NACNST,YACNST        construction yard
    BuildPower    =GAPOWR,NAPOWR,NANRCT,YAPOWR power
    BuildRefinery =GAREFN,NAREFN,YAREFN        ore refinery
    BuildBarracks =GAPILE,NAHAND,YABRCK        barracks
    BuildWeapons  =GAWEAP,NAWEAP,YAWEAP        war factory
    BuildRadar    =GAAIRC,NARADR,AMRADR,NAPSIS radar
    BuildTech     =GATECH,NATECH,YATECH        battle lab
    BuildAA       =NASAM,NAFLAK,YAGGUN         anti-air
    BuildPDefense =ATESLA,GTGCAN,TESLA,YAGGUN,YAPSYT  base defense

    PowerSurplus  =50         build power until the surplus reaches this %
    WarRatio      =.2 / WarLimit=3   war factories as a share of the base
    AARatio       =.2 / AALimit=15
    DefenseRatio  =.4 / DefenseLimit=40
    AutocreateTime=.5         average game minutes between 'autocreate' teams,
                              NOT a unit every 0.5 s (Beta.ini spells the unit
                              out, and Extreme ships .5 rather than Beta's 1)

The [Easy]/[Normal]/[Difficult] sections all say BuildTime=.6 here, so no
difficulty scaling can be read from this file; the shipped tiers live in
rulesmd's AI h/m/e lists instead.

This module is a reference table, not a live policy: nothing imports it.  The
opening's build order is hardcoded in ra2_env.BUILD_GOALS, which cites this
file for provenance only, and that order was hand-trimmed for match pacing --
power, barracks, refinery -- so it is NOT the priority list below.
"""
from __future__ import annotations

# 内部 ID -> 我们给规划器的名字模式
BUILTIN_BUILD_ORDER = [
    # (builtin key, our name pattern, how many)
    ("BuildPower",    r"Power\s+Plant|Tesla\s+Reactor|Bio\s+Reactor", 1),
    ("BuildRefinery", r"Ore\s+Refinery", 1),
    ("BuildBarracks", r"Barracks", 1),
    ("BuildWeapons",  r"War\s+Factory", 1),
    ("BuildRadar",    r"Airforce\s+Command|Radar\s+Tower|Psychic\s+Sensor", 1),
    ("BuildAA",       r"Patriot|Flak\s+Cannon|Gattling\s+Cannon", 2),
    ("BuildPDefense", r"Pill\s+Box|Sentry\s+Gun|Prism\s+Cannon|Tesla\s+Coil", 2),
    ("BuildTech",     r"Battle\s+Lab", 1),
]

# 内置 AI 的比例参数（用于"何时进攻/造多少"的启发式）
POWER_SURPLUS = 0.50       # PowerSurplus=50 (percentage)
WAR_RATIO = 0.20           # WarRatio=.2 -- share of the base that is war factories
WAR_LIMIT = 3
AA_RATIO = 0.20
AA_LIMIT = 15
DEFENSE_RATIO = 0.40
DEFENSE_LIMIT = 40
AUTOCREATE_MINUTES = 0.5   # AutocreateTime=.5 -- game minutes between teams


def build_goals_for() -> list[str]:
    """The goal list (name patterns) in the priority order the game's AI uses.

    Each pattern carries every faction's building as an alternative, so there
    is no faction filter to pass in.
    """
    return [pat for _key, pat, _n in BUILTIN_BUILD_ORDER]


def defense_target_count() -> int:
    """How many defenses the built-in AI aims for (DefenseLimit=40 teams, but
    per base we scale it down to a sane number for one skirmish base)."""
    return 4
