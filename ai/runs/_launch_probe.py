"""Launch env127 once and observe whether the game process survives."""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import psutil  # noqa: E402

from env.game_manager import (GameManager,  # noqa: E402
                              hidden_desktop_startupinfo)

INST = AI / "instances" / "env127"
PORT = 14648


def ws_up() -> bool:
    try:
        socket.create_connection(("127.0.0.1", PORT), 0.5).close()
        return True
    except OSError:
        return False


def main() -> int:
    gm = GameManager(game_dir=INST, ws_port=PORT)
    print("PROBE tunnel_port=%d ws_port=%d" % (gm.tunnel_port, PORT),
          flush=True)
    gm.ensure_tunnel()
    proc = subprocess.Popen(
        [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
        cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        (INST / "restart_req").unlink(missing_ok=True)
    except OSError:
        pass
    try:
        for i in range(10):
            time.sleep(5)
            procs = []
            for p in psutil.process_iter(["pid", "exe"]):
                try:
                    exe = p.info.get("exe") or ""
                except Exception:
                    continue
                if "gamemd" in exe.lower():
                    procs.append((p.info["pid"], exe))
            print("PROBE t=%ds exitcode=%s is_game_running=%s ws_up=%s "
                  "procs=%s" % ((i + 1) * 5, proc.poll(),
                                gm.is_game_running(), ws_up(), procs),
                  flush=True)
            if proc.poll() is not None and not procs:
                print("PROBE_LAUNCHER_EXITED_EARLY", proc.returncode,
                      flush=True)
                break
        print("PROBE_DONE", flush=True)
        return 0
    finally:
        try:
            gm.stop_game()
        except Exception as exc:
            print("PROBE stop_game:", exc, flush=True)
        try:
            gm.stop_tunnel()
        except Exception as exc:
            print("PROBE stop_tunnel:", exc, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
