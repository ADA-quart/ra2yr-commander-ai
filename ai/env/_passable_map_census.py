"""Passability census across the local map pool.

The mask calibration (M2q) rests on one map: env127 has zero ``p=6 Impassable``
cells and a single Beach negative, so the rule's coverage of those classes is
unmeasured.  This script re-points ``spawnmap.ini`` at each candidate map,
starts a fresh game process per map, and dumps the same per-``PassabilityType``
histogram :mod:`env._passable_census` prints -- the goal is to pick maps that
actually contain the missing classes.

Run explicitly with::

  C:\\Users\\Alpha\\.conda\\envs\\ra2ai\\python.exe -u env/_passable_map_census.py
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")
os.environ.setdefault("RA2YRCPP_FASTLOOP", "1")

from env._passable_census import report  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def md5(path: Path) -> str:
    if not path.is_file():
        return "missing"
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pool() -> dict[str, Path]:
    import pyra2yr
    out: dict[str, Path] = {}
    for src in sorted((Path(pyra2yr.__file__).parent / "data").glob("*.map")):
        out[src.stem] = src
    for src in sorted((AI / "game_ai1").glob("*.mmx")):
        out[src.stem] = out.get(src.stem, src)
    return out


def wait_dead(gm, timeout: float = 90.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not gm.is_game_running():
            return True
        time.sleep(2.0)
    return False


def is_mix(path: Path) -> bool:
    # The shipped YR multiplayer maps (.mmx) are MIX containers, not INI text --
    # only the engine can unpack them, so they must be loaded by filename.
    with open(path, "rb") as f:
        return f.read(1) == b"\x00"


def get_scenario(ini: Path) -> str:
    m = re.search(rb"(?m)^Scenario=([^\r\n]*)", ini.read_bytes())
    return m.group(1).decode("latin-1") if m else ""


def set_scenario(ini: Path, value: str) -> None:
    # spawn.ini is CRLF + latin-1: replace only up to the line break so neither
    # the newline style nor a non-ASCII player name can drift.
    ini.write_bytes(re.sub(rb"(?m)^Scenario=[^\r\n]*",
                           b"Scenario=" + value.encode("latin-1"),
                           ini.read_bytes(), count=1))


def census_one(name: str, src: Path, game_dir: Path, port: int) -> int:
    extra: Path | None = None
    if is_mix(src):
        target = game_dir / src.name
        if not target.is_file():
            shutil.copyfile(src, target)
            extra = target
        set_scenario(game_dir / "spawn.ini", src.name)
    else:
        shutil.copyfile(src, game_dir / "spawnmap.ini")
        set_scenario(game_dir / "spawn.ini", "spawnmap.ini")
    env = RA2Env(port=port, game_dir=str(game_dir), frame_skip=10,
                 poll_frequency=30, move_cooldown=4, max_steps=10 ** 6)
    code = 1
    try:
        env.reset()
        code = report(env)
    except Exception as e:  # noqa: BLE001
        print("MAPCENSUS_FAIL map=%s err=%r" % (name, e), flush=True)
    finally:
        gm = env.gm
        env.close()
        if not wait_dead(gm):
            print("MAPCENSUS_WARN map=%s game process still alive" % name,
                  flush=True)
        if extra is not None:
            extra.unlink(missing_ok=True)
    print("MAPCENSUS_DONE map=%s rc=%d" % (name, code), flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env127"))
    ap.add_argument("--port", type=int, default=14648)
    ap.add_argument("--maps", default="",
                    help="comma-separated subset of the pool (default: all)")
    ap.add_argument("--dll-master", default=str(AI / "game_ai1" / "libra2yrcpp.dll"))
    args = ap.parse_args()

    game_dir = Path(args.game_dir).resolve()
    smap = game_dir / "spawnmap.ini"
    sspawn = game_dir / "spawn.ini"
    bak = game_dir / "spawnmap.census.bak"
    sbak = game_dir / "spawn.census.bak"

    avail = pool()
    names = ([s.strip() for s in args.maps.split(",") if s.strip()]
             if args.maps else sorted(avail))
    missing = [n for n in names if n not in avail]
    if missing:
        print("MAPCENSUS_NO_SUCH_MAP %s (available: %s)"
              % (missing, sorted(avail)), flush=True)
        return 2

    print("MAPCENSUS_BEGIN maps=%s" % names, flush=True)
    print("MAPCENSUS_DLL instance=%s master=%s"
          % (md5(game_dir / "libra2yrcpp.dll"), md5(Path(args.dll_master))),
          flush=True)
    shutil.copyfile(smap, bak)
    rc_sum = 0
    try:
        for name in names:
            print("\n===== MAPCENSUS map=%s src=%s ====="
                  % (name, avail[name]), flush=True)
            rc_sum += census_one(name, avail[name], game_dir, args.port)
    finally:
        shutil.copyfile(bak, smap)
        bak.unlink(missing_ok=True)
        print("MAPCENSUS_RESTORED spawnmap.ini rc_sum=%d/%d"
              % (rc_sum, len(names)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
