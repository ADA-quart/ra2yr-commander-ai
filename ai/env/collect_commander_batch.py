"""Collect stratified commander-teacher shards for the P3 PoC dataset."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
INST = AI / "instances" / "env127"
RECORD = AI / "env" / "record_commander.py"
RUNS = AI / "runs"


def set_key(text: str, key: str, value: str) -> str:
    pat = re.compile(r"(?m)^%s=.*$" % re.escape(key))
    repl = "%s=%s" % (key, value)
    if pat.search(text):
        return pat.sub(repl, text, count=1)
    return text.replace("[Settings]\n", "[Settings]\n" + repl + "\n", 1)


def set_handicap(text: str, value: int) -> str:
    pat = re.compile(r"(?ms)(^\[HouseHandicaps\]\s*\n)(.*?)(?=^\[|\Z)")
    m = pat.search(text)
    if not m:
        return text + "\n[HouseHandicaps]\nMulti2=%d\n" % value
    body = re.sub(r"(?m)^Multi2=.*$", "Multi2=%d" % value, m.group(2))
    return text[:m.start(2)] + body + text[m.end(2):]


def merge(paths: list[Path], out: Path) -> None:
    import numpy as np
    chunks = {}
    for path in paths:
        data = np.load(path, allow_pickle=False)
        for key in data.files:
            chunks.setdefault(key, []).append(data[key])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{
        key: np.concatenate(values) for key, values in chunks.items()
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(RUNS))
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spawn = INST / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    shards = []
    scenarios = [
        ("low4_gentle", 4, 1, 2, 2, 500),
        ("mid6_normal", 6, 1, 2, 2, 550),
        ("mid8_hard", 8, 1, 1, 2, 600),
        ("high12_harsh", 12, 1, 0, 0, 600),
        ("economy8", 8, 0, 2, 2, 400),
    ]
    try:
        for i, (name, units, ai_players, ai_diff, handicap,
                steps) in enumerate(scenarios):
            text = set_key(original, "UnitCount", str(units))
            text = set_key(text, "AIPlayers", str(ai_players))
            text = set_key(text, "AIDifficulty", str(ai_diff))
            text = set_key(text, "Seed", str(1000 + i))
            text = set_key(text, "GameID", str(14000 + i))
            text = set_handicap(text, handicap)
            spawn.write_text(text, encoding="latin-1")
            out = out_dir / ("commander_%s.npz" % name)
            cmd = [
                args.python, "-u", str(RECORD),
                "--steps", str(steps), "--units", str(units),
                "--ai-players", str(ai_players),
                "--ai-difficulty", str(ai_diff),
                "--handicap", str(handicap),
                "--sample-every", "1", "--out", str(out),
            ]
            print("COMMANDER_BATCH_START", name, "steps", steps,
                  "units", units, "ai_players", ai_players,
                  "ai", ai_diff, "handicap", handicap,
                  flush=True)
            rc = subprocess.run(cmd, cwd=str(AI)).returncode
            if rc != 0 or not out.exists():
                raise RuntimeError("scenario %s failed rc=%d" % (name, rc))
            shards.append(out)
        merged = out_dir / "commander_f0_poc2k.npz"
        merge(shards, merged)
        print("COMMANDER_BATCH_OK shards=%d merged=%s"
              % (len(shards), merged), flush=True)
        return 0
    finally:
        spawn.write_text(original, encoding="latin-1")
        print("COMMANDER_BATCH_RESTORED spawn.ini", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
