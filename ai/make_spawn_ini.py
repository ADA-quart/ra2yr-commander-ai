"""Generate spawn.ini / spawnmap.ini / ra2yrcpp.json for the AI game instance.

This is what the CnCNet spawner (gamemd-spawn-ra2yrcpp.exe) reads to start a
match directly - no menus, no RA2MD.EXE launcher needed. The patched spawner
loads libra2yrcpp.dll and calls init_iservice from its own entry point, so
ra2yrcpp hooks are installed before the game executes its first instruction.

Usage:
    conda run -n ra2ai python make_spawn_ini.py [--players 1|2] [--lan-ip x.x.x.x]
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from pyra2yr.game import GameInstance, MultiGameInstanceConfig

PYRA2YR_DATA = Path(__import__("pyra2yr").__file__).parent / "data"
GAME_DIR = Path(r"C:\Projects\hsjj\ai\game_ai1")
INSTANCE_ROOT = Path(r"C:\Projects\hsjj\ai\instances")
NO_OVERRIDE = Path(r"C:\Projects\hsjj\ai\data\no_override.ini")


def build_config(n_players: int, lan_ip: str, n_ai: int = 0,
                 unit_count: int = 0, credits: int = 10000,
                 player_side: str = "1", ai_side: str = "6",
                 ai_difficulty: int = 0,
                 map_path=None, superweapons: bool = True,
                 short_game: bool = True, crates: bool = False,
                 game_speed: int = 1) -> MultiGameInstanceConfig:
    players = []
    colors = ["Red", "Yellow", "Green", "Blue"]
    for i in range(n_players):
        players.append({
            "name": f"player_{i}",
            "color": colors[i % len(colors)],
            "side": player_side,
            "location": i,
            "is_host": i == 0,
            "ws_port": 14521 + i,
        })
    for i in range(n_ai):
        players.append({
            "name": f"AI_{i + 1}",
            "color": colors[(n_players + i) % len(colors)],
            "side": ai_side,
            "location": n_players + i,
            "ai_difficulty": ai_difficulty,
        })
    d = {
        "base_directory": str(INSTANCE_ROOT),
        "game_data_directory": str(GAME_DIR),
        "ini_overrides": [str(NO_OVERRIDE)],
        "spawner_name": "gamemd-spawn-ra2yrcpp.exe",
        "protocol": "zero",
        "tunnel_address": lan_ip,
        "tunnel_port": 50000,
        "scenario": {
            "map_path": map_path or str(PYRA2YR_DATA / "arctic_circle.map"),
            "start_credits": credits,
            # 0 = fastest (≈285 engine frames/s on this box) which makes a
            # match end in ~30 s against the in-game AI - useless for training.
            # 1 = normal speed (≈60 frames/s).
            "game_speed": game_speed,
            "short_game": short_game,
            "superweapons": superweapons,
            "seed": 123,
            "unit_count": unit_count,
            "ra2_mode": False,
        },
        "players": players,
    }
    return MultiGameInstanceConfig.from_dict(json.loads(json.dumps(d)))


def set_ini_key(path: Path, key: str, value: str) -> None:
    text = path.read_text(encoding="latin-1")
    if re.search(r"(?m)^%s=" % re.escape(key), text):
        text = re.sub(r"(?m)^%s=.*$" % re.escape(key),
                     "%s=%s" % (key, value), text, count=1)
    else:
        text = text.replace("[Settings]\n",
                            "[Settings]\n%s=%s\n" % (key, value), 1)
    path.write_text(text, encoding="latin-1")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--ai", type=int, default=0, choices=[0, 1, 2, 3],
                    help="number of in-game AI opponents added to the match")
    ap.add_argument("--units", type=int, default=0,
                    help="starting units per player (0 = just the MCV)")
    ap.add_argument("--credits", type=int, default=10000)
    ap.add_argument("--lan-ip", default="127.0.0.1",
                    help="tunnel address written into spawn.ini (LAN IP for real matches)")
    ap.add_argument("--map", default=None,
                    help="map file copied as spawnmap.ini (default arctic_circle)")
    ap.add_argument("--side", default="1",
                    help="player country index (0-8: US/KR/FR/DE/UK/LY/IQ/CU/RU)")
    ap.add_argument("--ai-side", default="6", help="AI country index")
    ap.add_argument("--ai-difficulty", type=int, default=0, choices=[0, 1, 2],
                    help="Built-in AI difficulty. Measured 2026-11-09: the AI's "
                         "starting money is 5x Credits at every difficulty "
                         "(10k->50k, 20k->100k); difficulty changes behaviour, "
                         "not starting cash.")
    ap.add_argument("--superweapons", choices=["on", "off"], default="on")
    ap.add_argument("--short-game", choices=["on", "off"], default="on")
    ap.add_argument("--crates", choices=["on", "off"], default="off")
    args = ap.parse_args()

    superweapons = args.superweapons == "on"
    short_game = args.short_game == "on"
    crates = args.crates == "on"
    cfg = build_config(args.players, args.lan_ip, args.ai, args.units,
                       args.credits, player_side=args.side,
                       ai_side=args.ai_side,
                       ai_difficulty=args.ai_difficulty, map_path=args.map,
                       superweapons=superweapons, short_game=short_game,
                       crates=crates)
    for i in range(args.players):
        gi = GameInstance(cfg, i, game_uid=0)
        gi.prepare_instance_directory()
        set_ini_key(gi.instance_dir / "spawn.ini", "Crates",
                    "True" if crates else "False")
        print(f"[ok] instance {i}: {gi.instance_dir}")
        if i == 0:
            for name in ("spawn.ini", "spawnmap.ini"):
                dst = GAME_DIR / name
                shutil.copy(gi.instance_dir / name, dst)
                print(f"[ok] copied {name} -> {dst}")
            # Pin the difficulty the benchmarks use. Starting money is 5x
            # Credits at every difficulty (measured 2026-11-09), so this knob
            # only changes AI behaviour.
            sp = GAME_DIR / "spawn.ini"
            txt = sp.read_text(encoding="latin-1")
            if "AIDifficulty" not in txt:
                txt = txt.replace("[Settings]\n", "[Settings]\nAIDifficulty=0\n", 1)
                sp.write_text(txt, encoding="latin-1")
                print("[ok] pinned AIDifficulty=0")
            # keep our own ra2yrcpp.json (port 14521 + LAN regex)
            rj = GAME_DIR / "ra2yrcpp.json"
            print(f"[ok] kept existing {rj} (port 14521)")

    print("\n--- spawn.ini (player 0) ---")
    print((INSTANCE_ROOT / "player_0" / "spawn.ini").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
