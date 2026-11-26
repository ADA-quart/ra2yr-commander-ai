"""Build runs/unit_roles.json: every playable type -> role tags, from rulesmd.

The teacher learned its units one at a time (dog, miner, AA, Prism) because
nothing in the pipeline ever turned the whole rules table into roles.  This
script does that once, offline: it reads the extracted combat rows
(``env/tensor_rules.full.json``) and the rulesmd sections they came from, and
writes one record per type with the fields purchase logic needs.

Roles are derived from measured fields only -- no name lists except for the
``superweapon`` flag, which rulesmd itself declares (``SuperWeapon=``).  Any
field the extractor does not carry yet (``Category``, ``Owner``,
``MovementZone``, ``Adjacent``, ``Size``, ``ThreatPosed``) is read here
directly from rulesmd and marked ``extra=True`` so the next extractor pass can
absorb it without changing the schema.

    python runs/_unit_roles.py            # writes runs/unit_roles.json
    python runs/_unit_roles.py --report   # also print the role matrix
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

AI = pathlib.Path(__file__).resolve().parents[1]
RULES = AI / "data" / "rulesmd.ini"
ROWS = AI / "env" / "tensor_rules.full.json"
OUT = AI / "runs" / "unit_roles.json"

TYPE_LISTS = (("InfantryTypes", "infantry"), ("VehicleTypes", "vehicle"),
              ("AircraftTypes", "aircraft"), ("BuildingTypes", "building"))

ROTOR = "{92612C46-F71F-11D1-AC9F-006008055BB5}"
FIXED_WING = "{4A582746-9839-11D1-B709-00A024DDAFD1}"

# rulesmd armour columns, in the engine's own order (env/extract_rules.py).
# Infantry wear none/flak/plate, vehicles light/medium/heavy, structures
# wood/steel/concrete.  Roles are read off the verse multipliers instead of the
# ``AntiInfantryValue``/``AntiArmorValue`` fields: rulesmd leaves those at 0 on
# almost every unit (they are AI hints, not stats), which is why the first
# pass produced 8 "anti_infantry" types in the whole table.
INFANTRY_ARMORS = (0, 1, 2)
VEHICLE_ARMORS = (3, 4, 5)
STRUCTURE_ARMORS = (6, 7, 8)
ARMOR_COUNT = 11


# Fields rulesmd carries that the extractor does not export yet.
EXTRA_KEYS = ("owner", "category", "movementzone", "adjacent", "size",
              "threatposed", "canoccupyfire", "capturable", "trainable",
              "superweapon", "superweapon2", "buildlimit", "passengers",
              "gunner", "deploysinto", "undeploysinto", "cloakable")


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {}
    cur = None
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"^\[(.+)\]\s*(;.*)?$", s)
        if m:
            cur = m.group(1).strip().lower()
            sections[cur] = {}
            continue
        if cur is not None and "=" in s:
            k, v = s.split("=", 1)
            sections[cur].setdefault(k.strip().lower(), v.split(";")[0].strip())
    return sections


def type_kinds(sections) -> dict[str, str]:
    kinds: dict[str, str] = {}
    for list_name, kind in TYPE_LISTS:
        entries = sections.get(list_name.lower(), {})
        for idx, value in entries.items():
            try:
                order = int(idx)
            except ValueError:
                order = 0
            section = value.split()[0].strip().lower()
            if section and section not in kinds:
                kinds[section] = kind
            _ = order
    return kinds


def num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def dps_matrix(row: dict) -> dict:
    """Damage per second against infantry / armour / structures, per weapon.

    ``_weapon_score`` in the teacher already divides by cooldown and applies
    the verse multiplier for one armour id, but nothing ever summarised the
    multipliers into roles, so purchasing could only see "some DPS".  A Prism
    Tank's 100 damage is 10/s against a tank and 20/s against concrete -- the
    second number is what breaks a defended base, and it is invisible to a
    single-verse ranking.
    """
    rof = num(row.get("cooldown"), 1.0) or 1.0
    # Burst is shots per volley and rulesmd's ROF does not include them, but
    # uncapped it turns C4 (SEAL's 2500-damage Sapper) into "5250 dps vs
    # infantry".  Four is the largest real volley in the Allied roster.
    burst = min(4.0, max(1.0, num(row.get("burst"), 1.0)))
    verses = list(row.get("verses") or [])

    def mult(armors):
        vals = [float(verses[a]) for a in armors if a < len(verses)]
        return max(vals) if vals else 1.0

    def dmg(armors, damage):
        return damage * mult(armors) * burst / rof

    d = num(row.get("damage"))
    # The secondary slot is deliberately absent from all three numbers.  It is
    # contextual in rulesmd -- GI's Para (paradrop), Tanya/SEAL's Sapper (C4 on
    # a building you stand next to), Guardian GI's MissileLauncher (only while
    # deployed) -- and the extractor carries no verses for it.  Air capability
    # reads the secondary separately, because that slot is always the AA gun.
    return {
        "dps_infantry": dmg(INFANTRY_ARMORS, d),
        "dps_armor": dmg(VEHICLE_ARMORS, d),
        "dps_building": dmg(STRUCTURE_ARMORS, d),
    }


def roles_for(row: dict, extra: dict, kind: str) -> list[str]:
    roles: set[str] = set()
    building = bool(row.get("is_building"))
    damage = num(row.get("damage"))
    sdamage = num(row.get("secondary_damage"))
    rng = num(row.get("range"))
    speed = num(row.get("speed"))
    dps = dps_matrix(row)
    # `aa_any` alone is not air capability: [DOG] carries
    # ``Secondary=VirtualScanner`` (AA=yes, Damage=0) and [ENGINEER]'s DefuseKit
    # is AA=yes with Damage=1, so both read as "can hit air" while neither can
    # shoot an aircraft down.  Real AA weapons start at the IFV's 25.
    aa_damage = (damage * max(1.0, num(row.get("burst"), 1.0))
                 if row.get("aa") else 0.0) + \
        (sdamage if row.get("secondary_aa") else 0.0)
    aa = aa_damage >= 10.0
    move = str(extra.get("movementzone", "")).lower()
    cat = str(extra.get("category", "")).lower()
    loc = str(row.get("locomotor", ""))

    if row.get("is_base_defense"):
        roles.add("defense")
    if row.get("harvester") or row.get("refinery"):
        roles.add("economy")
    if building and num(row.get("power")) > 0:
        roles.add("economy")
    if building and (row.get("factory") or row.get("refinery")):
        roles.add("production")
    if building and (str(row.get("build_cat", "")).lower() == "tech"
                     or (num(row.get("tech_level")) >= 8 and damage <= 0
                         and not roles)):
        roles.add("tech")
    if extra.get("superweapon") or extra.get("superweapon2"):
        roles.add("superweapon")
    if kind == "aircraft" or loc in (ROTOR, FIXED_WING):
        roles.add("air")
    if "water" in move or "naval" in cat:
        roles.add("naval")
    if aa:
        roles.add("anti_air")
    if not building and dps["dps_infantry"] >= 5.0:
        roles.add("anti_infantry")
    if not building and dps["dps_armor"] >= 5.0:
        roles.add("anti_armor")
    if not building and damage + sdamage >= 5.0:
        roles.add("combat")
        # Outranging a Pill Box (5.5) or a Prism (8) is what makes a unit a
        # siege piece; a tank that only does 0.6x to concrete is not one.
        if dps["dps_building"] >= 15.0 and rng >= 8.0:
            roles.add("siege")
        if speed >= 0.3:
            roles.add("fast")
    if not building and damage + sdamage < 5.0 and not roles:
        roles.add("support")
    if not building and extra.get("passengers"):
        roles.add("transport")
    elif building and num(row.get("max_occupants")) > 0:
        roles.add("garrison")
    return sorted(roles)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    sections = parse_ini(RULES.read_text(encoding="latin-1"))
    kinds = type_kinds(sections)
    rows = json.loads(ROWS.read_text(encoding="utf-8"))

    out = []
    seen_roles: collections.Counter = collections.Counter()
    owners: collections.Counter = collections.Counter()
    for row in rows:
        section = str(row.get("section") or row.get("name") or "").lower()
        sec = sections.get(section, {})
        extra = {k: sec.get(k) for k in EXTRA_KEYS if sec.get(k)}
        kind = kinds.get(section, "")
        roles = roles_for(row, extra, kind)
        dps = dps_matrix(row)
        owners[str(extra.get("owner", ""))] += 1
        seen_roles.update(roles)
        out.append({
            "section": section.upper(),
            "display_name": row.get("display_name"),
            "kind": kind or ("building" if row.get("is_building") else "unknown"),
            "roles": roles,
            "cost": row.get("cost"),
            "max_hp": row.get("max_hp"),
            "speed": row.get("speed"),
            "range": row.get("range"),
            "damage": row.get("damage"),
            "cooldown": row.get("cooldown"),
            "aa_any": row.get("aa_any"),
            "ag_any": row.get("ag_any"),
            "dps_infantry": round(dps["dps_infantry"], 3),
            "dps_armor": round(dps["dps_armor"], 3),
            "dps_building": round(dps["dps_building"], 3),
            "anti_infantry": row.get("anti_infantry"),
            "anti_armor": row.get("anti_armor"),
            "anti_air": row.get("anti_air"),
            "cell_spread": row.get("cell_spread"),
            "percent_at_max": row.get("percent_at_max"),
            "power": row.get("power"),
            "tech_level": row.get("tech_level"),
            "prerequisite": row.get("prerequisite"),
            "build_cat": row.get("build_cat"),
            "sight": row.get("sight"),
            "locomotor": row.get("locomotor"),
            "extra": extra,
        })

    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("UNIT_ROLES_OK types=%d roles=%s -> %s"
          % (len(out), dict(seen_roles.most_common()), OUT.name))
    print("owner field present on %d/%d types; category on %d"
          % (len(rows) - owners.get("", 0), len(rows),
             sum(1 for r in out if r["extra"].get("category"))))
    if args.report:
        for kind in ("infantry", "vehicle", "aircraft"):
            print("\n-- %s with combat roles" % kind)
            for r in sorted(out, key=lambda x: x["display_name"] or ""):
                if r["kind"] == kind and "combat" in r["roles"]:
                    print("  %-24s %-22s %6s cr %4s hp r%4s d%5s aa=%d %s"
                          % (r["section"], (r["display_name"] or "")[:22],
                             r["cost"], r["max_hp"], r["range"], r["damage"],
                             int(bool(r["aa_any"])), ",".join(r["roles"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
