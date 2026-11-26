"""Create N parallel game instance directories for vectorised training.

Each instance is a mostly-symlinked copy of game_ai1:
  * regular files      -> hard links (same NTFS volume, zero extra space)
  * subdirectories     -> junctions (no admin rights needed on Windows)
  * per-instance files -> real files: spawn.ini, spawnmap.ini, ra2yrcpp.json,
                          ra2yrcpp.log (each instance needs its own port)

Usage:
    conda run -n ra2ai python env/make_instances.py [count] [base_port]
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

AI_DIR = Path(r"C:\Projects\hsjj\ai")
SRC = AI_DIR / "game_ai1"
DST_ROOT = AI_DIR / "instances"

# Files that must be per-instance (identical copies would clash).
PER_INSTANCE = {"spawn.ini", "spawnmap.ini", "ra2yrcpp.json", "ra2yrcpp.log",
                "syringe.log", "gamenet.log"}


def make_instance(idx: int, port: int, players: int = 1, ai: int = 1,
                  units: int = 8, credits: int = 20000) -> Path:
    d = DST_ROOT / f"env{idx}"
    d.mkdir(parents=True, exist_ok=True)

    for f in SRC.iterdir():
        t = d / f.name
        if f.is_dir():
            if not t.exists():
                subprocess.run(["cmd", "/c", "mklink", "/J", str(t), str(f)],
                               capture_output=True, text=True)
            continue
        if f.name in PER_INSTANCE:
            continue
        if t.exists():
            continue
        try:
            os.link(f, t)                       # hard link
        except OSError:
            shutil.copy2(f, t)                  # fallback (different volume)

    # per-instance ra2yrcpp config
    (d / "ra2yrcpp.json").write_text(json.dumps({
        "port": port,
        "allowedHostsRegex": "0.0.0.0|127.0.0.1",
        "logFilename": "ra2yrcpp.log",
    }, indent=2))

    # per-instance spawn.ini: generate for the SOURCE dir then copy + retarget
    subprocess.run([str(Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")),
                    str(AI_DIR / "make_spawn_ini.py"),
                    "--players", str(players), "--ai", str(ai),
                    "--units", str(units), "--credits", str(credits)],
                   cwd=str(AI_DIR), capture_output=True, text=True)
    for name in ("spawn.ini", "spawnmap.ini"):
        src = SRC / name
        if src.exists():
            shutil.copy2(src, d / name)

    # Unique GameID per instance: pyra2yr hardcodes GameID=12850 and CnCNet
    # treats it as the room identifier, so identical values make concurrent
    # instances kick each other out of their matches.
    sp = d / "spawn.ini"
    if sp.exists():
        txt = sp.read_text(encoding="latin-1")
        txt = txt.replace("GameID=12850", f"GameID={12850 + idx}")
        # also make the local UDP tunnel port unique so instances never
        # share a relay socket
        txt = txt.replace("Port=50000", f"Port={50000 + idx}")
        # The [Settings] player UDP port must be unique too: two instances
        # sharing it break each other's networking (observed 2026-10-16:
        # env2 kept Port=13360 and env0's match silently quit mid-training).
        txt = txt.replace("Port=13360", f"Port={13360 + idx}", 1)
        sp.write_text(txt, encoding="latin-1")
    return d


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    base_port = int(sys.argv[2]) if len(sys.argv) > 2 else 14521
    for i in range(count):
        port = base_port + i
        d = make_instance(i, port)
        exists = (d / "gamemd-spawn-ra2yrcpp.exe").exists()
        print(f"[env{i}] port={port} dir={d}  exe={'ok' if exists else 'MISSING'}")
    print(f"\ncreated {count} instances under {DST_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
