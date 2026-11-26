"""Extract original rulesmd.ini from MIX and emit Tensor Core type JSON."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.mix_reader import MixFile, load_xcc_names  # noqa: E402


XCC = ROOT / "vendor" / "RA2YR_ReSource" / "src" / "system" / "xcc_names.hpp"
EXPAND = ROOT / "game_ai1" / "expandmd01.mix"
OUT_INI = ROOT / "data" / "rulesmd.ini"
OUT_JSON = ROOT / "env" / "tensor_rules.json"
TICKS_PER_STEP = 10.0
ARMOR_ORDER = (
    "none", "flak", "plate", "light", "medium", "heavy",
    "wood", "steel", "concrete", "special_1", "special_2",
)
ARMOR_INDEX = {name: i for i, name in enumerate(ARMOR_ORDER)}
PLAYABLE_OWNERS = {
    "british", "french", "germans", "americans", "alliance",
    "russians", "confederation", "africans", "arabs", "yuricountry",
}


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    sections: dict[str, dict[str, str]] = {}
    cur: dict[str, str] | None = None
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            cur = sections.setdefault(name, {})
            continue
        if cur is not None and "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip().lower()] = v.strip()
    return sections


def as_float(value: str | None, default: float = 0.0) -> float:
    if value is None:
        return default
    m = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)",
                  value.replace(",", ""))
    return float(m.group(0)) if m else default


def as_int(value: str | None, default: int = 0) -> int:
    return int(as_float(value, float(default)))


def parse_percent(value: str | None, default: float = 1.0) -> float:
    """Parse RA2 percentage syntax (``25%``) or a fractional value."""
    if value is None or not value.strip():
        return default
    number = as_float(value)
    return number / 100.0 if "%" in value else number


def parse_verses(value: str | None) -> list[float]:
    """Parse the 11-entry armor multiplier vector in engine order."""
    if value is None or not value.strip():
        return [1.0] * len(ARMOR_ORDER)
    out: list[float] = []
    for token in value.split(","):
        token = token.strip()
        if token:
            out.append(parse_percent(token))
    out = out[:len(ARMOR_ORDER)]
    if len(out) < len(ARMOR_ORDER):
        out.extend([1.0] * (len(ARMOR_ORDER) - len(out)))
    return out


def as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "yes", "true", "on"}


def get_section(sections: dict[str, dict[str, str]], name: str):
    if name in sections:
        return sections[name]
    target = name.lower()
    for key, value in sections.items():
        if key.lower() == target:
            return value
    return {}


def weapon_from_section(sections: dict[str, dict[str, str]],
                        name: str) -> dict:
    """Extract the fields consumed by the tensor combat kernel."""
    if not name:
        return {
            "name": "", "damage": 0.0, "rof": 0.0, "range": 0.0,
            "minimum_range": 0.0, "burst": 1, "speed": 0.0,
            "projectile": "", "warhead": "", "ambient_damage": 0.0,
            "aa": False, "ag": True,
        }
    w = get_section(sections, name)
    if not w:
        return {
            "name": name, "damage": 0.0, "rof": 0.0, "range": 0.0,
            "minimum_range": 0.0, "burst": 1, "speed": 0.0,
            "projectile": "", "warhead": "", "ambient_damage": 0.0,
            "aa": False, "ag": True,
        }
    damage = as_float(w.get("damage"))
    rof = as_float(w.get("rof"), 30.0)
    rng = as_float(w.get("range"), 4.0)
    minimum_range = as_float(w.get("minimumrange"), 0.0)
    burst = max(1, as_int(w.get("burst"), 1))
    if damage <= 0:
        rng = 0.0
        minimum_range = 0.0
    projectile = w.get("projectile", "")
    proj = get_section(sections, projectile) if projectile else {}
    return {
        "name": name,
        "damage": damage,
        "rof": rof,
        "range": rng,
        "minimum_range": minimum_range,
        "burst": burst,
        "speed": as_float(w.get("speed"), 0.0),
        "projectile": projectile,
        "warhead": w.get("warhead", ""),
        "ambient_damage": as_float(w.get("ambientdamage"), 0.0),
        # The engine gates air/ground on the projectile, not the weapon:
        # [AAHeatSeeker] and [FlakProj] are AA=yes AG=no (air only), while a
        # weapon with no projectile entry defaults to ground.
        "aa": as_bool(proj.get("aa")),
        "ag": as_bool(proj.get("ag"), True),
    }


def warhead_from_section(sections: dict[str, dict[str, str]],
                         name: str) -> dict:
    """Extract the real armor-verse and splash fields from rulesmd.ini."""
    wh = get_section(sections, name)
    return {
        "name": name,
        "verses": parse_verses(wh.get("verses")),
        "prone_damage": parse_percent(wh.get("pronedamage"), 1.0),
        "cell_spread": as_float(wh.get("cellspread"), 0.0),
        "cell_inset": as_float(wh.get("cellinset"), 0.0),
        "percent_at_max": parse_percent(wh.get("percentatmax"), 1.0),
        "conventional": as_bool(wh.get("conventional")),
        "wall": as_bool(wh.get("wall")),
        "wood": as_bool(wh.get("wood")),
        "tiberium": as_bool(wh.get("tiberium")),
        "radiation": as_bool(wh.get("radiation")),
        "mind_control": as_bool(wh.get("mindcontrol")),
        "parasite": as_bool(wh.get("parasite")),
        "temporal": as_bool(wh.get("temporal")),
        "affects_allies": as_bool(wh.get("affectsallies")),
    }


WEAPON_SLOT_KEYS = ("primary", "secondary") + tuple(
    "weapon%d" % i for i in range(1, 18))


def weapon_slots(s: dict[str, str]) -> list[str]:
    """Every weapon slot the section declares, primary first.

    [E1] Secondary=Para is the weapon a deployed GI fires (Report
    GIAttackDeployed, 25 damage / ROF 15 / range 5 against M60's 15 / 20 / 4),
    and [GGI] Secondary=MissileLauncher is the anti-air missile.  [FV] instead
    declares WeaponCount=17 with Weapon1..Weapon17 chosen by the passenger, so
    a single secondary cannot describe it -- that unit is flagged
    `conditional_weapons` and never statically scored.
    """
    out: list[str] = []
    for key in WEAPON_SLOT_KEYS:
        slot = (s.get(key) or "").strip()
        if slot and slot not in out:
            out.append(slot)
    return out


def spec_from_section(sections: dict[str, dict[str, str]],
                      section: str, name: str,
                      is_building: bool) -> dict | None:
    s = get_section(sections, section)
    if not s:
        return None
    hp = as_float(s.get("strength"))
    cost = as_float(s.get("cost"))
    if hp <= 0:
        return None
    speed = as_float(s.get("speed")) / 256.0 * TICKS_PER_STEP
    # A few sections (SREF, YAGGUN) declare only Weapon1/Weapon2; the engine
    # treats those as the primary/secondary slots.
    primary = ((s.get("primary") or s.get("weapon1") or
                s.get("secondary") or s.get("weapon2") or "").strip())
    slots = weapon_slots(s)
    ordered = [primary] + [n for n in slots if n != primary]
    parsed = [weapon_from_section(sections, n) for n in ordered if n]
    weapon = parsed[0] if parsed else weapon_from_section(sections, "")
    # "Secondary" is whatever the engine may fire besides the primary: the
    # deployed gun for [E1], the AA missile for [GGI], and the support beam for
    # [GAPRIS] ([PrismSupport] Range=8).  A zero-damage slot is a parachute or
    # a dummy and is skipped so it cannot masquerade as a second weapon.
    extra = [w for w in parsed[1:] if float(w.get("damage") or 0.0) > 0.0]
    secondary = extra[0] if extra else weapon_from_section(sections, "")
    declared = as_int(s.get("weaponcount"), 0)
    weapon_count = max(declared, len(ordered), 1 if primary else 0)
    warhead_name = weapon["warhead"]
    warhead = warhead_from_section(sections, warhead_name)
    armor = (s.get("armor") or "").strip().lower()
    armor_id = ARMOR_INDEX.get(armor, -1)
    verses = warhead["verses"] if warhead_name else [1.0] * len(ARMOR_ORDER)
    if is_building:
        speed = 0.0
        if primary:
            damage = weapon["damage"]
            rng = weapon["range"]
            cooldown = max(1.0, weapon["rof"] / TICKS_PER_STEP)
        else:
            damage = 0.0
            rng = 0.0
            cooldown = 0.0
    else:
        damage = weapon["damage"]
        rng = weapon["range"]
        cooldown = max(1.0, weapon["rof"] / TICKS_PER_STEP)
        if damage <= 0:
            rng = 0.0
            cooldown = 0.0
    build_time = as_float(s.get("buildtime"))
    if build_time <= 0:
        build_time = max(1.0, cost / 10.0)
    return {
        "name": name,
        "section": section,
        "max_hp": hp,
        "speed": speed,
        "range": rng,
        "damage": damage,
        "cooldown": cooldown,
        "cost": cost,
        "build_time": build_time / TICKS_PER_STEP,
        "is_building": is_building,
        "value": max(1.0, cost / 100.0),
        "armor": armor,
        "armor_id": armor_id,
        "primary": primary,
        "secondary": (s.get("secondary") or "").strip(),
        "weapon": primary,
        "warhead": warhead_name,
        "verses": verses,
        "burst": weapon["burst"],
        "minimum_range": weapon["minimum_range"],
        "projectile": weapon["projectile"],
        "aa": weapon["aa"],
        "ag": weapon["ag"],
        # Any-slot air capability.  The primary-only `aa` is what the defense
        # picker needs (a Prism's support beam must not make it an AA tower),
        # while procurement needs to know whether the unit can answer aircraft
        # at all -- Guardian GI's M60 cannot, its MissileLauncher can.
        "aa_any": any(bool(w["aa"]) for w in parsed),
        "ag_any": any(bool(w["ag"]) for w in parsed),
        "secondary_weapon": secondary["name"],
        "secondary_damage": float(secondary["damage"]),
        "secondary_range": float(secondary["range"]),
        "secondary_aa": bool(secondary["aa"]),
        "secondary_ag": bool(secondary["ag"]),
        "weapon_count": weapon_count,
        "conditional_weapons": declared > 2 or len(extra) > 1,
        "deployer": as_bool(s.get("deployer")),
        "deploy_fire": as_bool(s.get("deployfire")),
        "can_be_occupied": as_bool(s.get("canbeoccupied")),
        "max_occupants": as_int(s.get("maxnumberoccupants"), 0),
        "guard_range": as_float(s.get("guardrange"), -1.0),
        "is_base_defense": as_bool(s.get("isbasedefense")),
        "anti_infantry": as_float(s.get("antiinfantryvalue"), 0.0),
        "anti_armor": as_float(s.get("antiarmorvalue"), 0.0),
        "anti_air": as_float(s.get("antiairvalue"), 0.0),
        "weapon_speed": weapon["speed"],
        "cell_spread": warhead["cell_spread"],
        "percent_at_max": warhead["percent_at_max"],
        "prone_damage": warhead["prone_damage"],
        "affects_allies": warhead["affects_allies"],
        "prerequisite": s.get("prerequisite", ""),
        "display_name": s.get("name", ""),
        "tech_level": as_float(s.get("techlevel"), -1.0),
        # The engine hides these from a side that has not captured the other
        # side's tech building; the live item mask does not model that, so the
        # rule teacher has to read the flags or press a button that never fires
        # (Chrono Ivan: 401 presses in target11 env5, zero deliveries).
        "requires_stolen_soviet_tech":
            as_bool(s.get("requiresstolensoviettech")),
        "requires_stolen_allied_tech":
            as_bool(s.get("requiresstolenalliedtech")),
        "sight": as_float(s.get("sight"), 0.0),
        "power": as_float(s.get("power"), 0.0),
        # GUID, upper-cased with braces.  The rotor/plane locomotors are the
        # only rulesmd field that separates a BlackHawk (VehicleType, built
        # from the War Factory) from a tank, and target18 (2026-10-22) still
        # bought 3-26 of them per episode because the live catalog calls it a
        # vehicle.
        # Where the type may travel and which rulesmd category owns it.  The
        # teacher bought Aegis Cruisers and BlackHawk Transports as "mobile AA"
        # (round27b env5 pressed the helicopter three times for 3000 credits)
        # because nothing in the exported row said one needs water and the
        # other flies; ``locomotor`` only marks the flying ones.
        "movementzone": (s.get("movementzone") or "").strip(),
        "category": (s.get("category") or "").strip(),
        "owner": (s.get("owner") or "").strip(),
        "locomotor": (s.get("locomotor") or "").strip().upper(),
        "factory": s.get("factory", ""),
        "build_cat": s.get("buildcat", ""),
        "powered": as_bool(s.get("powered")),
        "powered_special": as_bool(s.get("poweredspecial")),
        "storage": as_float(s.get("storage"), 0.0),
        "harvester": as_bool(s.get("harvester")),
        "refinery": as_bool(s.get("refinery")),
    }


def playable(sections: dict[str, dict[str, str]], section: str) -> bool:
    s = get_section(sections, section)
    owners = {x.strip().lower() for x in (s.get("owner") or "").split(",")}
    return (bool(owners & PLAYABLE_OWNERS) and
            as_float(s.get("techlevel"), -1.0) >= 0.0 and
            as_float(s.get("cost"), 0.0) > 0.0)


def power_rules_from_sections(
        sections: dict[str, dict[str, str]]) -> dict[str, float]:
    """Read the exact [General] production/power knobs used by the engine."""
    general = get_section(sections, "General")
    return {
        "min_low_power_production_speed": as_float(
            general.get("minlowpowerproductionspeed"), 0.5),
        "max_low_power_production_speed": as_float(
            general.get("maxlowpowerproductionspeed"), 0.8),
        "low_power_penalty_modifier": as_float(
            general.get("lowpowerpenaltymodifier"), 1.0),
        "multiple_factory": as_float(
            general.get("multiplefactory"), 0.8),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mix", type=Path, default=EXPAND)
    ap.add_argument("--xcc", type=Path, default=XCC)
    ap.add_argument("--out-ini", type=Path, default=OUT_INI)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--playable", action="store_true")
    args = ap.parse_args()
    names = load_xcc_names(args.xcc)
    mix = MixFile(args.mix, names)
    raw = mix.extract_name("rulesmd.ini")
    args.out_ini.parent.mkdir(parents=True, exist_ok=True)
    args.out_ini.write_bytes(raw)
    text = raw.decode("utf-8", errors="replace")
    sections = parse_ini(text)
    curated = [
        ("E1", "infantry", False),
        ("MTNK", "tank", False),
        ("GAPOWR", "building", True),
        ("CMIN", "miner", False),
        ("GAREFN", "refinery", True),
        ("GAPILE", "barracks", True),
        ("GAWEAP", "factory", True),
        ("GADEPT", "depot", True),
    ]
    specs = []
    for section, name, building in curated:
        spec = spec_from_section(sections, section, name, building)
        if spec:
            specs.append(spec)
    if args.full or args.playable:
        seen = {s["section"].upper() for s in specs}
        lists = [
            ("infantrytypes", False),
            ("vehicletypes", False),
            ("aircrafttypes", False),
            ("buildingtypes", True),
        ]
        for list_name, building in lists:
            for _, value in get_section(sections, list_name).items():
                section = value.split()[0].strip()
                if not section or section.upper() in seen:
                    continue
                if args.playable and not playable(sections, section):
                    continue
                spec = spec_from_section(
                    sections, section, section.lower(), building)
                if spec:
                    specs.append(spec)
                    seen.add(section.upper())
    if len(specs) < 3:
        raise SystemExit(f"only extracted {len(specs)} curated types")
    # UnitType/InfantryType don't carry Factory= themselves.  Resolve the
    # required factory from their prerequisite buildings that do.
    factory_by_section = {
        s["section"].upper(): s.get("factory", "")
        for s in specs
        if s.get("is_building") and s.get("factory")
    }
    for spec in specs:
        if spec.get("is_building") or spec.get("factory"):
            continue
        for token in spec.get("prerequisite", "").split(","):
            factory = factory_by_section.get(token.strip().upper(), "")
            if factory:
                spec["factory"] = factory
                break
    suffix = (".playable" if args.playable else
              (".full" if args.full else ""))
    out_json = (args.out_json.with_name(
        args.out_json.stem + suffix + args.out_json.suffix)
        if suffix else args.out_json)
    out_json.write_text(
        json.dumps(specs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    used_weapons = sorted({w for s in specs
                           for w in (s["weapon"],
                                     s.get("secondary_weapon")) if w})
    used_warheads = sorted({s["warhead"] for s in specs if s["warhead"]})
    weapons = {
        name: weapon_from_section(sections, name) for name in used_weapons
    }
    warheads = {
        name: warhead_from_section(sections, name) for name in used_warheads
    }
    manifest = {
        "schema": "ra2-tensor-rules-v2",
        "source": {
            "mix": str(args.mix),
            "ini": str(args.out_ini),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "sections": len(sections),
        },
        "armor_order": list(ARMOR_ORDER),
        "power_rules": power_rules_from_sections(sections),
        "types": specs,
        "weapons": weapons,
        "warheads": warheads,
    }
    out_manifest = out_json.with_name(
        out_json.stem + ".manifest" + out_json.suffix)
    out_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(raw).hexdigest()
    print("EXTRACT_RULES_OK", len(raw), "bytes", len(sections), "sections",
          len(specs), "types", len(weapons), "weapons",
          len(warheads), "warheads", "out", out_json,
          "manifest", out_manifest, digest)
    for spec in specs[:8]:
        print(spec["section"], "->", spec["name"],
              "hp", spec["max_hp"], "cost", spec["cost"],
              "dmg", spec["damage"], "range", spec["range"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
