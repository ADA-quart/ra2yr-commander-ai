"""Normalize the native RA2 instances used by the farm.

The spawner reads one ``spawn.ini`` per instance.  Several instances were
created by older experiments and had different AI/country/unit settings.
This tool copies the current env0 baseline to env0-15 while preserving the
per-instance ports and game IDs that must stay unique.

Run only while all farm game processes are stopped.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


AI = Path(r"C:\Projects\hsjj\ai")
ROOT = AI / "instances"
N_ENVS = 16
BASE_GAME_ID = 12850
BASE_PORT = 13360
BASE_TUNNEL = 50000
BASE_WS = 14521

REQUIRED = {
    "AIPlayers": "1",
    "UnitCount": "12",
    "Credits": "20000",
    "Side": "1",
}

PROFILES = {
    # One new stressor per stage; AIDifficulty stays fixed so the
    # HouseHandicaps effect remains measurable.
    "basic": {
        "SuperWeapons": "False",
        "Crates": "False",
        "ShortGame": "True",
        "AIDifficulty": "2",
        "HouseHandicaps": "2",
    },
    "mid": {
        "SuperWeapons": "True",
        "Crates": "False",
        "ShortGame": "True",
        "AIDifficulty": "2",
        "HouseHandicaps": "1",
    },
    "hard": {
        "SuperWeapons": "True",
        "Crates": "True",
        "ShortGame": "True",
        "AIDifficulty": "2",
        "HouseHandicaps": "0",
    },
}


def _set_setting(lines: list[str], key: str, value: str) -> list[str]:
    pat = re.compile(r"^%s=" % re.escape(key))
    hits = [i for i, line in enumerate(lines) if pat.match(line)]
    if not hits:
        raise RuntimeError("missing setting %s" % key)
    for i in hits:
        lines[i] = "%s=%s" % (key, value)
    return lines


def _set_section_value(lines: list[str], section: str, key: str,
                       value: str) -> list[str]:
    in_section = False
    found = False
    out = []
    for line in lines:
        if line.startswith("[") and line.endswith("]"):
            in_section = line == "[%s]" % section
        if in_section and re.match(r"^%s=" % re.escape(key), line):
            out.append("%s=%s" % (key, value))
            found = True
        else:
            out.append(line)
    if not found:
        raise RuntimeError("missing [%s] %s" % (section, key))
    return out


def _force_map_skip_score(text: str) -> str:
    if re.search(r"(?m)^SkipScore=", text):
        return re.sub(r"(?m)^SkipScore=.*$", "SkipScore=yes", text,
                      count=1)
    return re.sub(r"(?m)^\[Basic\]\r?\n",
                  lambda m: m.group(0) + "SkipScore=yes\n",
                  text, count=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="basic")
    args = ap.parse_args()
    profile = PROFILES[args.profile]

    template_path = ROOT / "env0" / "spawn.ini"
    template = template_path.read_text(encoding="latin-1")
    base_lines = template.splitlines()
    if not template.endswith("\n"):
        base_lines.append("")

    lines = list(base_lines)
    lines = _set_setting(lines, "AIPlayers", REQUIRED["AIPlayers"])
    lines = _set_setting(lines, "UnitCount", REQUIRED["UnitCount"])
    lines = _set_setting(lines, "Credits", REQUIRED["Credits"])
    lines = _set_setting(lines, "Side", REQUIRED["Side"])
    for key in ("SuperWeapons", "Crates", "ShortGame", "AIDifficulty"):
        lines = _set_setting(lines, key, profile[key])
    lines = _set_section_value(lines, "HouseCountries", "Multi2", "6")
    lines = _set_section_value(lines, "HouseHandicaps", "Multi2",
                               profile["HouseHandicaps"])
    base_lines = lines

    map_src = ROOT / "env0" / "spawnmap.ini"
    map_text = _force_map_skip_score(
        map_src.read_text(encoding="latin-1"))
    json_src = ROOT / "env0" / "ra2yrcpp.json"
    for n in range(N_ENVS):
        inst = ROOT / ("env%d" % n)
        lines = list(base_lines)
        lines = _set_setting(lines, "GameID", str(BASE_GAME_ID + n))
        lines = _set_setting(lines, "Port", str(BASE_PORT + n))
        lines = _set_section_value(lines, "Tunnel", "Port",
                                   str(BASE_TUNNEL + n))
        text = "\r\n".join(lines)
        with open(inst / "spawn.ini", "w", encoding="latin-1",
                  newline="") as fh:
            fh.write(text)

        with open(inst / "spawnmap.ini", "w", encoding="latin-1",
                  newline="") as fh:
            fh.write(map_text)
        cfg = json.loads(json_src.read_text())
        cfg["port"] = BASE_WS + n
        (inst / "ra2yrcpp.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Validate the fields that affect training semantics.
    report = []
    for n in range(N_ENVS):
        inst = ROOT / ("env%d" % n)
        text = (inst / "spawn.ini").read_text(encoding="latin-1")
        got = {}
        for key in ("AIPlayers", "AIDifficulty", "UnitCount", "Credits",
                    "Side", "SuperWeapons", "Crates", "ShortGame"):
            m = re.search(r"(?m)^%s=(\S+)" % re.escape(key), text)
            got[key] = m.group(1) if m else None
        hc = re.search(r"(?ms)\[HouseCountries\]\s*Multi2=(\d+)", text)
        hh = re.search(r"(?ms)\[HouseHandicaps\]\s*Multi2=(\d+)", text)
        cfg = json.loads((inst / "ra2yrcpp.json").read_text())
        (inst / "config_profile.txt").write_text(args.profile + "\n",
                                                 encoding="utf-8")
        report.append(
            "env%d profile=%s %s hc=%s hh=%s ws=%d map_sha=%s"
            % (n, args.profile,
               " ".join("%s=%s" % kv for kv in got.items()),
               hc.group(1) if hc else None,
               hh.group(1) if hh else None,
               cfg["port"],
               __import__("hashlib").sha256(
                   (inst / "spawnmap.ini").read_bytes()).hexdigest()[:12]))
        for key, want in REQUIRED.items():
            if got[key] != want:
                raise RuntimeError("env%d %s=%s, expected %s"
                                   % (n, key, got[key], want))
        for key in ("SuperWeapons", "Crates", "ShortGame", "AIDifficulty"):
            if got[key] != profile[key]:
                raise RuntimeError("env%d %s=%s, expected profile %s"
                                   % (n, key, got[key], profile[key]))
        if hh is None or hh.group(1) != profile["HouseHandicaps"]:
            raise RuntimeError("env%d handicap=%s, expected %s"
                               % (n, hh.group(1) if hh else None,
                                  profile["HouseHandicaps"]))

    out = AI / "runs" / "instance_config_unified.txt"
    out.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
