"""Collect a small multi-scenario Native BC dataset for the macro commander."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
INST = AI / "instances" / "env127"
RECORD = AI / "env" / "record_teacher.py"
RUNS = AI / "runs"


SCENARIOS = [
    # name, units, ai_difficulty, handicap, seed, steps, attack_min, defend_min
    ("low4_gentle", 4, 2, 2, 401, 300, 10, 6),
    ("mid6_normal", 6, 1, 2, 402, 360, 10, 6),
    ("mid8_hard", 8, 0, 0, 403, 400, 12, 8),
    ("high12_hard", 12, 0, 0, 404, 400, 12, 8),
]


def faction_scenarios(faction: int, episodes: int, start_episode: int = 0):
    """Mix force size, AI strength and match horizon inside one faction."""
    variants = [
        (4, 2, 2, 8, 4, 400),
        (6, 1, 2, 8, 4, 800),
        (8, 0, 0, 10, 6, 1200),
        (12, 0, 0, 10, 6, 600),
    ]
    out = []
    for ep in range(start_episode, start_episode + episodes):
        units, ai_diff, handicap, attack_min, defend_min, steps = \
            variants[ep % len(variants)]
        out.append((
            "f%d_%03d" % (faction, ep),
            units, ai_diff, handicap, 1000 + faction * 100 + ep,
            steps, attack_min, defend_min,
        ))
    return out


def set_key(text: str, key: str, value: str) -> str:
    pat = re.compile(r"(?m)^%s=.*$" % re.escape(key))
    repl = "%s=%s" % (key, value)
    if pat.search(text):
        return pat.sub(repl, text, count=1)
    return text.replace("[Settings]\n", "[Settings]\n" + repl + "\n", 1)


def set_section_key(text: str, section: str, key: str, value: str) -> str:
    pat = re.compile(r"(?ms)(^\[%s\]\s*\n)(.*?)(?=^\[|\Z)"
                     % re.escape(section))
    m = pat.search(text)
    repl = "%s=%s" % (key, value)
    if not m:
        return text + "\n[%s]\n%s\n" % (section, repl)
    body = re.sub(r"(?m)^%s=.*$" % re.escape(key), repl, m.group(2))
    if body == m.group(2) and not re.search(r"(?m)^%s=" % re.escape(key),
                                            body):
        body = body.rstrip("\r\n") + ("\r\n" if "\r\n" in body else "\n") \
            + repl + ("\r\n" if "\r\n" in body else "\n")
    return text[:m.start(2)] + body + text[m.end(2):]


def set_handicap(text: str, value: int) -> str:
    pat = re.compile(r"(?ms)(^\[HouseHandicaps\]\s*\n)(.*?)(?=^\[|\Z)")
    m = pat.search(text)
    if not m:
        return text + "\n[HouseHandicaps]\nMulti2=%d\n" % value
    body = re.sub(r"(?m)^Multi2=.*$", "Multi2=%d" % value, m.group(2))
    return text[:m.start(2)] + body + text[m.end(2):]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(INST))
    ap.add_argument("--port", type=int, default=14648)
    ap.add_argument("--out-dir", default=str(RUNS))
    ap.add_argument("--faction", type=int, default=None,
                    help="player faction/side index for a shard (0-8)")
    ap.add_argument("--episodes", type=int, default=0,
                    help="episodes for --faction; mixed horizons, 14 ~= 10k")
    ap.add_argument("--start-episode", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--ai-side", type=int, default=6)
    args = ap.parse_args()

    inst = Path(args.game_dir)
    spawn = inst / "spawn.ini"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = spawn.read_text(encoding="latin-1")
    env = os.environ.copy()
    env.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
    env.setdefault("RA2YRCPP_FASTBRIDGE", "1")
    env.setdefault("RA2YRCPP_FASTCMD", "1")
    outs: list[Path] = []
    try:
        scenarios = (faction_scenarios(args.faction, args.episodes,
                                       args.start_episode)
                     if args.faction is not None and args.episodes > 0
                     else SCENARIOS)
        for i, (name, units, ai_diff, handicap, seed, steps,
                attack_min, defend_min) in enumerate(scenarios):
            text = set_key(base, "UnitCount", str(units))
            text = set_key(text, "AIDifficulty", str(ai_diff))
            text = set_key(text, "Seed", str(seed))
            text = set_key(text, "GameID", str(12977 + i))
            if args.faction is not None:
                text = set_key(text, "Side", str(args.faction))
                text = set_section_key(
                    text, "HouseCountries", "Multi2", str(args.ai_side))
            text = set_handicap(text, handicap)
            spawn.write_text(text, encoding="latin-1")
            out = out_dir / ("bc_teacher_%s.npz" % name)
            cmd = [
                sys.executable, "-u", str(RECORD),
                "--game-dir", str(inst),
                "--port", str(args.port),
                "--steps", str(steps),
                "--attack-min", str(attack_min),
                "--defend-min", str(defend_min),
                "--out", str(out),
            ]
            print("BC_BATCH_START name=%s units=%d ai=%d handicap=%d "
                  "steps=%d" % (name, units, ai_diff, handicap, steps),
                  flush=True)
            rc = subprocess.run(cmd, env=env, cwd=str(AI),
                                timeout=max(600, steps * 3)).returncode
            if rc != 0:
                raise RuntimeError("scenario %s failed rc=%d" % (name, rc))
            if not out.exists():
                raise RuntimeError("scenario %s produced no dataset" % name)
            outs.append(out)
            time.sleep(3.0)
        print("BC_BATCH_OK", ",".join(p.name for p in outs), flush=True)
        return 0
    finally:
        spawn.write_text(base, encoding="latin-1")
        print("BC_BATCH_RESTORED spawn.ini", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
