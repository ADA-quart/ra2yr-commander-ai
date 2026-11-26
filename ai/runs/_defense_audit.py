"""Static audit of every base-defense number and relation in rulesmd.

Answers the questions the teacher currently guesses at:

1. How far does a defense actually reach?  ``GuardRange`` is absent from all
   eight ``IsBaseDefense=yes`` sections, and rulesmd's own comment above the
   key says "def=use weapon range", so the weapon's ``Range`` *is* the
   engagement radius.
2. Can it shoot air / buildings?  Anti-air lives on the projectile
   (``[AAHeatSeeker] AA=yes``), not on the weapon, and "can hurt a structure"
   is the warhead's ``Verses`` columns 6..8 (wood/steel/concrete).
3. What do towers do to each other?  ``[General] PrismSupport*`` plus the
   ``Secondary=PrismSupport`` weapon: every supporter within 8 cells adds
   150% of the firing beam, up to 8, and goes offline 45 frames.
   The Tesla Coil's ``Overpowerable=true`` + ``Secondary=OPCoilBolt`` is the
   other relation: a Tesla Trooper's ``AssaultBolt`` (range 1.83) recharges
   it, and a charged coil fires the 300-damage / range-8 bolt.
4. Which defenses die in a brownout?  ``Powered=yes`` sections do.

Run with the ra2ai interpreter from ``ai/``:

    python runs/_defense_audit.py
"""
from __future__ import annotations

import json
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
RULES = AI / "data" / "rulesmd.ini"
TABLE = AI / "env" / "tensor_rules.full.json"

ARMOUR = ("none", "flak", "plate", "light", "medium", "heavy",
          "wood", "steel", "concrete", "special9", "special10")


def sections() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    name = None
    for line in RULES.read_text(encoding="latin-1").splitlines():
        s = line.strip()
        head = s.split(";")[0].strip()
        if head.startswith("[") and head.endswith("]"):
            name = head[1:-1]
            out.setdefault(name, {})
            continue
        if name is None or "=" not in s or s.startswith(";"):
            continue
        key, value = s.split("=", 1)
        out[name].setdefault(key.strip(), value.split(";")[0].strip())
    return out


def pct(text: str) -> float:
    text = (text or "").strip().replace("%", "")
    try:
        return float(text) / 100.0
    except ValueError:
        return 0.0


def num(sec: dict, key: str, default: float = 0.0) -> float:
    try:
        return float((sec.get(key) or "").strip())
    except ValueError:
        return default


def main() -> int:
    rules = sections()
    general = rules.get("General", {})
    modifier = pct(general.get("PrismSupportModifier", "0"))
    support_max = int(num(general, "PrismSupportMax", 0))
    support_delay = general.get("PrismSupportDelay", "?")
    support_dur = general.get("PrismSupportDuration", "?")

    # ---- projectile -> can it hit air? ----------------------------------
    air_proj = sorted(name for name, sec in rules.items()
                      if sec.get("AA", "").lower() == "yes")
    both = sorted(name for name in air_proj
                  if rules[name].get("AG", "yes").lower() == "yes")
    air_only = sorted(set(air_proj) - set(both))
    print("PROJECTILE GATING: AA=yes -> %s" % ", ".join(air_proj))
    print("  air+ground  : %s" % ", ".join(both))
    print("  air-only    : %s" % ", ".join(air_only))

    rows = []
    for name, sec in rules.items():
        if sec.get("IsBaseDefense", "").lower() != "yes":
            continue
        prim_name = sec.get("Primary", "")
        prim = rules.get(prim_name, {})
        if not prim:
            continue
        warhead = rules.get(prim.get("Warhead", ""), {})
        verses = [pct(v) for v in (warhead.get("Verses") or "").split(",")]
        verses += [0.0] * (11 - len(verses))
        projectile = rules.get(prim.get("Projectile", ""), {})
        anti_air = projectile.get("AA", "").lower() == "yes"
        anti_ground = projectile.get("AG", "yes").lower() == "yes"
        rows.append({
            "section": name,
            "name": sec.get("Name") or sec.get("UIName", ""),
            "cost": sec.get("Cost", "?"),
            "power": num(sec, "Power"),
            "hp": sec.get("Strength", "?"),
            "tech": sec.get("TechLevel", "?"),
            "adj": sec.get("Adjacent", "?"),
            "sight": sec.get("Sight", "?"),
            "powered": sec.get("Powered", "").lower() == "yes",
            "overpower": sec.get("Overpowerable", "").lower() in
                         ("yes", "true"),
            "occupy": sec.get("CanBeOccupied", "").lower() == "yes",
            "occupants": sec.get("MaxNumberOccupants", "-"),
            "weapon_count": sec.get("WeaponCount", "-"),
            "range": num(prim, "Range"),
            "damage": num(prim, "Damage"),
            "rof": num(prim, "ROF"),
            "projectile": prim.get("Projectile", ""),
            "guard": sec.get("GuardRange", "=weapon"),
            "aa": anti_air,
            "ag": anti_ground,
            "vs_wood": verses[6],
            "vs_steel": verses[7],
            "vs_concrete": verses[8],
            "verses": verses,
            "secondary": sec.get("Secondary", ""),
            "ai": tuple(sec.get(f"Anti{k}Value", "-")
                        for k in ("Infantry", "Armor", "Air")),
            "threat": sec.get("ThreatPosed", "-"),
        })

    print("\n%-9s %-28s %5s %4s %4s %4s %4s %5s %5s %6s %4s %-5s %3s %3s %3s %-16s %-8s"
          % ("section", "name", "cost", "pow", "hp", "tech", "adj", "sight",
             "range", "dps", "ROF", "hits", "wod", "std", "con", "secondary",
             "AI i/a/air"))
    for r in rows:
        dps = (r["damage"] / (r["rof"] / 10.0)) if r["rof"] else 0.0
        hits = ("B" if r["ag"] else "") + ("A" if r["aa"] else "") or "-"
        print("%-9s %-28s %5s %4.0f %4s %4s %4s %5s %5.1f %6.1f %4.0f %-5s "
              "%3.0f%% %3.0f%% %3.0f%% %-16s %-8s"
              % (r["section"], r["name"], r["cost"], r["power"], r["hp"],
                 r["tech"], r["adj"], r["sight"], r["range"], dps, r["rof"],
                 hits, r["vs_wood"] * 100, r["vs_steel"] * 100,
                 r["vs_concrete"] * 100, r["secondary"] or "-",
                 "/".join(r["ai"])))

    # ---- the three relation families -------------------------------------
    print("\nRELATIONS")
    print("  prism support: modifier=+%d%%  max=%d  delay=%s frames  "
          "duration=%s frames  PrismType=%s"
          % (modifier * 100, support_max, support_delay, support_dur,
             general.get("PrismType", "?")))
    for r in rows:
        sec = rules[r["section"]]
        sec_w = rules.get(r["secondary"], {})
        if ("prism" in r["secondary"].lower() or
                sec_w.get("Warhead", "").lower() == "dummywarhead"):
            print("    %s -> Secondary=%s  (DummyWarhead support beam, "
                  "range %s)" % (r["section"], r["secondary"],
                                 sec_w.get("Range", "?")))
    print("  tesla overpower: Overpowerable=yes -> %s"
          % [r["section"] for r in rows if r["overpower"]])
    coil = rules.get("TESLA", {})
    for key in ("Primary", "Secondary"):
        w = rules.get(coil.get(key, ""), {})
        if w:
            print("    TESLA %s=%s damage=%s range=%s rof=%s"
                  % (key, coil.get(key), w.get("Damage"), w.get("Range"),
                     w.get("ROF")))
    shk = rules.get("SHK", {})
    for key in ("Primary", "Secondary"):
        w = rules.get(shk.get(key, ""), {})
        if w:
            print("    SHK %s=%s damage=%s range=%s rof=%s"
                  % (key, shk.get(key), w.get("Damage"), w.get("Range"),
                     w.get("ROF")))
    base_def = {name: sec for name, sec in rules.items()
                if sec.get("IsBaseDefense", "").lower() == "yes"}
    print("  occupancy fire: %s"
          % [(name, sec.get("MaxNumberOccupants"))
             for name, sec in base_def.items()
             if sec.get("CanBeOccupied", "").lower() == "yes"])
    print("  staged multi-weapon: %s"
          % [(name, sec.get("WeaponCount"), sec.get("WeaponStages"))
             for name, sec in base_def.items()
             if sec.get("WeaponCount")])
    print("  base adjacency: Adjacent= is the placement-connect radius (cells)")

    armed = {r["section"] for r in rows}
    weaponless = [name for name, sec in rules.items()
                  if sec.get("IsBaseDefense", "").lower() == "yes"
                  and name not in armed]
    print("  IsBaseDefense=yes but no Primary (bunker / addon): %s"
          % weaponless)

    # ---- what a brownout kills -------------------------------------------
    powered = [r["section"] for r in rows if r["powered"]]
    bare = [r["section"] for r in rows if not r["powered"]]
    print("\nBROWNOUT: Powered=yes -> %s" % powered)
    print("          Powered=no  -> %s  (still fire at 0 power)" % bare)

    # ---- prism cluster math ---------------------------------------------
    print("\nPRISM cluster, one firing tower + k supporters within %s cells:"
          % rules.get("PrismSupport", {}).get("Range", "?"))
    base = next(r for r in rows if r["section"] == "ATESLA")
    rof_s = base["rof"] / 10.0
    for k in range(0, support_max + 1):
        mult = 1.0 + modifier * k
        print("  k=%d  beam=%6.1f  vs steel=%6.1f  volley dps=%5.1f"
              % (k, base["damage"] * mult,
                 base["damage"] * mult * base["vs_steel"],
                 base["damage"] * mult * base["vs_steel"] / rof_s))
    print("  supporters are offline %s frames after lending, so a k-stack is"
          " a volley every %s frames, not k+1 beams per tick"
          % (support_delay, support_delay))

    print("\nGUARD RANGE: %d of %d defenses declare it; rulesmd comment at"
          " data/rulesmd.ini:3511 says \"def=use weapon range\"."
          % (sum(1 for r in rows if r["guard"] != "=weapon"), len(rows)))

    # ---- what the tensor table actually carries --------------------------
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    have = {str(r.get("display_name", "")) for r in table}
    missing = [r["name"] for r in rows if r["name"] and r["name"] not in have]
    print("DEFENSES MISSING FROM tensor_rules.full.json: %s"
          % (missing or "none"))
    keys = set()
    for r in table:
        keys |= set(r)
    for key in ("range", "weapon_speed", "secondary", "aa", "guard_range",
                "projectile", "verses", "power", "tech_level",
                "prerequisite", "sight"):
        print("TABLE_HAS %-14s %s" % (key, key in keys))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
