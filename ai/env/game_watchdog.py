"""Keep one game instance alive and healthy, outside the training process.

Why this exists: pyra2yr's websocket client does not shut down cleanly, so the
training process cannot reliably stop and restart the game by itself (the
second reconnect hangs with "no running event loop" leftovers). Instead the
training process only *connects*, and this watchdog owns the lifecycle:

  * make sure the tunnel for this instance is up
  * make sure a game process is running and its match is advancing
  * if the game died or froze, kill leftovers and relaunch

Usage:
    conda run -n ra2ai python -u env/game_watchdog.py [game_dir] [interval_s]
"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager          # noqa: E402

AI_DIR = Path(r"C:\Projects\hsjj\ai")
PYTHON = Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")


def match_advancing(game_dir: Path, window: float = 8.0) -> bool:
    """A running match keeps appending to ra2yrcpp.log (one state parse per
    engine frame). A frozen file means the match ended or the loop is stuck.

    This is deliberately dumb: an earlier version opened a pyra2yr connection
    to poll the frame counter, but that extra client kept failing and made the
    watchdog restart healthy games in a loop.
    """
    log = game_dir / "ra2yrcpp.log"
    try:
        s1 = log.stat().st_size
        time.sleep(window)
        s2 = log.stat().st_size
        return s2 > s1
    except Exception:
        return False


def crash_report_mtime(game_dir: Path) -> float:
    """Newest crash-report timestamp, or 0.

    CnCNet's build writes EXCEPT_CNCNET.TXT (not the plain except.txt the
    retail build uses) - that file appears together with the
    "Yuri's Revenge has encountered an internal error" dialog.
    """
    newest = 0.0
    for name in ("EXCEPT_CNCNET.TXT", "except.txt"):
        f = game_dir / name
        try:
            if f.exists():
                newest = max(newest, f.stat().st_mtime)
        except Exception:
            pass
    return newest


def main() -> int:
    game_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else AI_DIR / "game_ai1"
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
    gm = GameManager(game_dir=game_dir)
    print(f"[watchdog] instance={game_dir} port={gm.ws_port} "
          f"tunnel={gm.tunnel_port} interval={interval}s", flush=True)
    seen_crash = crash_report_mtime(game_dir)     # ignore old reports on start
    while True:
        try:
            gm.ensure_tunnel()
            mtime = crash_report_mtime(game_dir)
            if mtime > seen_crash:
                seen_crash = mtime
                print("[watchdog] CRASH DETECTED (new EXCEPT_CNCNET.TXT) "
                      "-> restarting game", flush=True)
                gm.stop_game()
                time.sleep(2)
            if not gm.is_game_running():
                print("[watchdog] game not running -> launching", flush=True)
                subprocess.Popen([str(game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                                  "-SPAWN", "-CD", "-LOG"], cwd=str(game_dir),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                # Map load + match start takes ~40-60 s on this machine; give
                # it 100 s before judging, otherwise the watchdog kills the
                # game mid-load and loops forever.
                time.sleep(100)
                continue
            if not match_advancing(game_dir):
                print("[watchdog] game stalled/ended -> restarting", flush=True)
                gm.stop_game()
                time.sleep(2)
                subprocess.Popen([str(game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                                  "-SPAWN", "-CD", "-LOG"], cwd=str(game_dir),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(100)
        except Exception as e:
            print(f"[watchdog] error: {type(e).__name__} {e}", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
