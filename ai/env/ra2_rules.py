"""Rules table read straight out of the game's own data.

``rulesmd.ini`` is unpacked from the shipped mixes (see ``env.mix_reader``), so
every capability claim about a unit - can it deploy, can it carry infantry, how
far does its gun reach, how much does it hurt each armour type - is a fact we
can read instead of guess.  The output feeds two things:

* action legality masks (only deployable units may receive a deploy order);
* teacher labels and offline analysis (what *should* this army do here).

Nothing in here touches the observation layout, so existing checkpoints stay
valid; capability bits can be added later as extra entity features.
"""
from __future__ import annotations

import configparser
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .extract_rules import ARMOR_INDEX, ARMOR_ORDER, parse_percent, parse_verses

AI = Path(__file__).resolve().parents[1]
DEFAULT_RULES = AI / "data" / "rulesmd.ini"
DEFAULT_OUT = AI / "data" / "capabilities.json"

YES = ("yes", "true", "1")


def _yes(raw: dict, key: str) -> bool:
    return str(raw.get(key, "no")).strip().lower() in YES


def _num(raw: dict, key: str, default: float = 0.0) -> float:
    try:
        return float(str(raw.get(key, default)).split(",")[0].strip())
    except (TypeError, ValueError):
        return default


def load_sections(path: Path = DEFAULT_RULES) -> dict[str, dict[str, str]]:
    """Parse rulesmd.ini into ``{section_id: {lower_key: value}}`.

    The file has inline ``;`` comments and duplicate-ish keys; last value wins,
    which matches how the engine treats redefined fields.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    sections: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in text.splitlines():
        line = line.split(";")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sid = line[1:-1].strip()
            current = sections.setdefault(sid, {})
            continue
        if current is None or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.split(";")[0].strip()
        if value:
            current[key.strip().lower()] = value
    return sections


@dataclass
class Weapon:
    weapon_id: str
    name: str = ""
    damage: float = 0.0
    range: float = 0.0
    minimum_range: float = 0.0
    rof: float = 0.0            # rounds per 24 game frames
    burst: float = 0.0
    projectile: str = ""
    warheads: list[str] = field(default_factory=list)


@dataclass
class Warhead:
    warhead_id: str
    spread: float = 0.0
    cellspread: float = 0.0
    organic: bool = False
    radiation: bool = False
    shieldable: bool = False
    inf_death: str = ""
    verses: list[float] = field(default_factory=list)
    prone_damage: float = 1.0
    percent_at_max: float = 1.0
    affects_allies: bool = False


@dataclass
class UnitType:
    type_id: str
    name: str
    kind: str = "unit"          # unit | aircraft (buildings come from the
                                # runtime type catalog, not from here)
    deployable: bool = False
    deploy_fire: bool = False
    deploy_fire_weapon: int = 1
    deploy_time: float = 0.0
    deploys_into: str = ""
    engineer: bool = False
    passengers: int = 0
    self_healing: bool = False
    capturable: bool = False
    armor: str = ""
    armor_id: int = -1
    category: str = ""
    speed: float = 0.0
    sight: float = 0.0
    tech_level: float = 0.0
    cost: float = 0.0
    build_time: float = 0.0
    prerequisite: str = ""
    primary: str = ""
    secondary: str = ""
    max_range: float = 0.0
    damages: list[float] = field(default_factory=list)


# The armour multipliers are the ``Verses=`` list on each warhead section: 11
# percentages in the engine's own armour order (ARMOR_ORDER above, the same one
# env/extract_rules.py uses).  ``Versus=`` as a key does not exist in this
# rulesmd -- that is why an earlier read of the file concluded the table was
# missing.  Damage against a target armour is therefore
# weapon.Damage * warhead.Verses[armor], and needs no guesswork or wiki.


def parse(path: Path = DEFAULT_RULES) -> dict:
    sections = load_sections(path)

    warheads: dict[str, Warhead] = {}
    for sid, raw in sections.items():
        if not any(k in raw for k in ("verses", "cellspread", "spread",
                                      "infdeath", "organic", "shieldable")):
            continue
        warheads[sid] = Warhead(
            warhead_id=sid,
            spread=_num(raw, "spread"),
            cellspread=_num(raw, "cellspread"),
            organic=_yes(raw, "organic"),
            radiation=_yes(raw, "radiation"),
            shieldable=_yes(raw, "shieldable"),
            inf_death=raw.get("infdeath", ""),
            verses=parse_verses(raw.get("verses")),
            prone_damage=parse_percent(raw.get("pronedamage"), 1.0),
            percent_at_max=parse_percent(raw.get("percentatmax"), 1.0),
            affects_allies=_yes(raw, "affectsallies"))

    weapons: dict[str, Weapon] = {}
    for sid, raw in sections.items():
        if "damage" not in raw or "warhead" not in raw:
            continue
        shots = [raw.get("warhead", ""), raw.get("burstwarhead", "")]
        weapons[sid] = Weapon(
            weapon_id=sid,
            name=raw.get("name", ""),
            damage=_num(raw, "damage"),
            range=_num(raw, "range"),
            minimum_range=_num(raw, "minrange"),
            rof=_num(raw, "rof"),
            burst=_num(raw, "burst"),
            projectile=raw.get("projectile", ""),
            warheads=[w.strip() for w in shots if w.strip()])

    units: dict[str, UnitType] = {}
    for sid, raw in sections.items():
        name = raw.get("name", "")
        if not name:
            continue
        if not any(k in raw for k in ("primary", "secondary", "armor",
                                      "speed", "cost", "passengers",
                                      "deployer", "buildtime")):
            continue
        kind = "aircraft" if "aircraft" in raw.get("category", "").lower() \
            else "unit"
        primary = raw.get("primary", "")
        secondary = raw.get("secondary", "")
        shots = [w for w in (primary, secondary) if w in weapons]
        max_range = max((weapons[w].range for w in shots), default=0.0)
        damages = [weapons[w].damage for w in shots]
        deploys_into = raw.get("deploysinto", "")
        deployable = _yes(raw, "deployer") or bool(deploys_into)
        armor = raw.get("armor", "")
        units[name] = UnitType(
            type_id=sid, name=name, kind=kind,
            deployable=deployable,
            deploy_fire=_yes(raw, "deployfire"),
            # rulesmd: "DeployFireWeapon = Index of weapon to fire while
            # deployed. 0 or 1. (def=1)" -- deployed means the Secondary.
            deploy_fire_weapon=int(_num(raw, "deployfireweapon", 1.0)),
            deploy_time=_num(raw, "deploytime"),
            deploys_into=deploys_into,
            engineer=_yes(raw, "engineer"),
            passengers=int(_num(raw, "passengers")),
            self_healing=_yes(raw, "selfhealing"),
            capturable=_yes(raw, "capturable"),
            armor=armor,
            armor_id=ARMOR_INDEX.get(armor.strip().lower(), -1),
            category=raw.get("category", ""),
            speed=_num(raw, "speed"),
            sight=_num(raw, "sight"),
            tech_level=_num(raw, "techlevel"),
            cost=_num(raw, "cost"),
            build_time=_num(raw, "buildtime"),
            prerequisite=raw.get("prerequisite", ""),
            primary=primary, secondary=secondary,
            max_range=max_range, damages=damages)

    hints = {}
    for raw in sections.values():
        for key in ("aiautodeployframedelay", "guardareatargetingdelay",
                    "normaltargetingdelay"):
            if key in raw:
                hints[key] = raw[key]

    return {"note": "damage vs armour = weapon.Damage * warhead.Verses["
                    "armor] using the 11-entry engine armour order "
                    + ",".join(ARMOR_ORDER),
            "ai_hints": hints,
            "units": {k: asdict(v) for k, v in units.items()},
            "weapons": {k: asdict(v) for k, v in weapons.items()},
            "warheads": {k: asdict(v) for k, v in warheads.items()}}


def build(path: Path = DEFAULT_RULES, out: Path | None = DEFAULT_OUT) -> dict:
    data = parse(path)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(data, indent=1, sort_keys=True),
                       encoding="utf-8")
    return data


class Capabilities:
    """Name -> capability lookup for the runtime type catalog."""

    def __init__(self, data: dict):
        self.units = data.get("units", {})
        self.weapons = data.get("weapons", {})
        self.warheads = data.get("warheads", {})

    @classmethod
    def load(cls, path: Path = DEFAULT_OUT) -> "Capabilities":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def get(self, name: str) -> UnitType | None:
        raw = self.units.get(str(name))
        return UnitType(**raw) if raw else None

    def deployable(self, name: str) -> bool:
        unit = self.get(name)
        return bool(unit and unit.deployable)

    def transports(self, name: str) -> int:
        unit = self.get(name)
        return int(unit.passengers) if unit else 0

    def captures(self, name: str) -> bool:
        unit = self.get(name)
        return bool(unit and unit.engineer)

    def shots(self, name: str) -> list[Weapon]:
        """This unit's own weapons, so a teacher can compare reach and rof."""
        unit = self.get(name)
        if unit is None:
            return []
        return [Weapon(**self.weapons[w]) for w in (unit.primary,
                                                   unit.secondary)
                if w in self.weapons]

    def deploy_names(self) -> set[str]:
        """Names the runtime type catalog uses, so masks can key off pointers."""
        return {str(name) for name, unit in self.units.items()
                if unit.get("deployable")}

    def versus(self, warhead_id: str, armor: str) -> float:
        wh = self.warheads.get(warhead_id)
        if not wh:
            return 1.0
        verses = wh.get("verses") or []
        index = ARMOR_INDEX.get(str(armor).strip().lower(), -1)
        if index < 0 or index >= len(verses):
            return 1.0
        return float(verses[index])

    def damage_vs(self, name: str, target_armor: str,
                  deployed: bool = False) -> float:
        """Effective damage of one shot, after the target's armour multiplier."""
        unit = self.get(name)
        if unit is None:
            return 0.0
        weapon_id = (unit.secondary if (deployed and unit.secondary
                                        and unit.deploy_fire_weapon == 1)
                     else unit.primary)
        weapon = self.weapons.get(weapon_id)
        if not weapon:
            return 0.0
        warheads = weapon.get("warheads") or []
        multiplier = max((self.versus(w, target_armor) for w in warheads),
                         default=1.0)
        return float(weapon.get("damage", 0.0)) * multiplier


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=str(DEFAULT_RULES))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--show", nargs="*", default=["GI", "Guardian GI",
                                                 "Engineer", "IFV",
                                                 "Flak Track",
                                                 "Grizzly Battle Tank",
                                                 "Mobile Construction Yard"])
    args = ap.parse_args()
    data = build(Path(args.rules), Path(args.out))
    units = data["units"]
    print("UNITS=%d WEAPONS=%d WARHEADS=%d"
          % (len(units), len(data["weapons"]), len(data["warheads"])))
    print("deployable=%d deploys_into=%d engineer=%d passengers>0=%d "
          "capturable=%d self_healing=%d"
          % (sum(1 for u in units.values() if u["deployable"]),
             sum(1 for u in units.values() if u["deploys_into"]),
             sum(1 for u in units.values() if u["engineer"]),
             sum(1 for u in units.values() if u["passengers"]),
             sum(1 for u in units.values() if u["capturable"]),
             sum(1 for u in units.values() if u["self_healing"])))
    print("AI_HINTS", data["ai_hints"])
    print("VERSES warheads=%d with-armour-table=%d"
          % (len(data["warheads"]),
             sum(1 for w in data["warheads"].values()
                 if len(w.get("verses") or []) == len(ARMOR_ORDER))))
    print("DEPLOYABLE " + ", ".join(sorted(
        "%s%s" % (u["name"], "(->%s)" % u["deploys_into"]
                  if u["deploys_into"] else "")
        for u in units.values() if u["deployable"])))
    print("TRANSPORTS " + ", ".join(sorted(
        "%s(%d)" % (u["name"], u["passengers"])
        for u in units.values() if u["passengers"])))
    caps = Capabilities(data)
    for name in args.show:
        unit = caps.get(name)
        print("LOOKUP %-24s %s" % (name, unit and asdict(unit)))
        for weapon in caps.shots(name):
            print("   WEAPON %-18s damage=%s range=%s rof=%s burst=%s "
                  "warheads=%s"
                  % (weapon.weapon_id, weapon.damage, weapon.range,
                     weapon.rof, weapon.burst, weapon.warheads))
