"""P6 probe: AI economy strength vs [HouseHandicaps] Multi2 (0 vs 2).

Launches env127 twice (5 min each), printing a per-house economy time
series (money / on-map object count) sampled every 20 s.  Stops early if
the human player gets defeated.  Restores Multi2=0 at the end.
"""
import asyncio
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Projects\hsjj\ai")
from env.game_manager import (GameManager,  # noqa: E402
                              hidden_desktop_startupinfo,
                              wait_for_match_async)
from pyra2yr.manager import Manager  # noqa: E402

INST = Path(r"C:\Projects\hsjj\ai\instances\env127")
SP = INST / "spawn.ini"


def set_handicap(val: int) -> None:
    txt = SP.read_text(encoding="latin-1")
    m = re.search(r"(\[HouseHandicaps\][\s\S]{0,200}?Multi2\s*=\s*)(\d+)", txt)
    assert m, "HouseHandicaps Multi2 not found"
    new = txt[: m.start(2)] + str(val) + txt[m.end(2):]
    SP.write_text(new, encoding="latin-1")
    print("[probe] spawn.ini HouseHandicaps Multi2=%d" % val, flush=True)


async def session(val: int, minutes: float) -> None:
    gm = GameManager(game_dir=INST, ws_port=14648)
    gm.stop_game()
    gm.ensure_tunnel()
    time.sleep(2)
    proc = subprocess.Popen(
        [str(INST / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
        cwd=str(INST), startupinfo=hidden_desktop_startupinfo(),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("[probe] hc=%d game pid=%d" % (val, proc.pid), flush=True)
    M = Manager(address="127.0.0.1", port=14648)
    M.poll_frequency = 5
    M.start()
    try:
        ok = await wait_for_match_async(timeout=300, ws_port=14648,
                                        manager=M)
        print("[probe] hc=%d match started: %s" % (val, ok), flush=True)
        if not ok:
            return
        t0 = time.time()
        last_frame = -1
        frozen = 0
        while time.time() - t0 < minutes * 60:
            s = M.state.s
            if s is not None:
                hs = list(s.houses)
                me = next((h for h in hs if h.current_player), None)
                parts = []
                for i, h in enumerate(hs):
                    nobj = sum(1 for o in s.objects
                               if o.on_map and o.pointer_house == h.self)
                    tag = "*" if (me is not None and h.self == me.self) else " "
                    df = "D" if h.defeated else " "
                    parts.append("h%d%s%sm=%s|obj=%d"
                                 % (i, tag, df, h.money, nobj))
                print("t=%3.0fs frame=%-5d %s"
                      % (time.time() - t0, s.current_frame,
                         "  ".join(parts)), flush=True)
                if me is not None and me.defeated:
                    print("[probe] hc=%d DEFEATED at t=%.0fs"
                          % (val, time.time() - t0), flush=True)
                    break
                if s.current_frame == last_frame:
                    frozen += 1
                    if frozen >= 4:
                        print("[probe] hc=%d state frozen at t=%.0fs "
                              "(match over?)" % (val, time.time() - t0),
                              flush=True)
                        break
                else:
                    frozen = 0
                    last_frame = s.current_frame
            await asyncio.sleep(15)
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=3)
        except Exception:
            pass
        gm.stop_game()
        time.sleep(5)


async def main():
    for val in (0, 2):
        set_handicap(val)
        await session(val, 5)
    set_handicap(0)
    print("[probe] done; spawn.ini restored to Multi2=0", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
