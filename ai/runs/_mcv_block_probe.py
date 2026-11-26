"""Does anything standing on the ConYard footprint block an MCV deployment?

`基地车部署是要看地形的` (2026-10-24) is one half of the rule; the other half is
what counts as "terrain".  Probe 1 (runs/_mcv_terrain_probe.py) measured that a
lone MCV deploys fine on open ground and the yard's 3x3 is anchored at the MCV
cell minus one.  This probe puts friendly units inside that 3x3 first, then
presses deploy, and reports whether the yard appears.

Throwaway match on env1, killed in `finally`.
"""
import asyncio
import hashlib
import os
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

import numpy as np                                              # noqa: E402
import psutil                                                   # noqa: E402

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from env import ra2_types as T                                  # noqa: E402
from pyra2yr.test_util import ExManager                         # noqa: E402
from pyra2yr import util as P                                   # noqa: E402
import ra2yrproto.ra2yr_pb2 as ra2yr                            # noqa: E402

INST = "env1"
WS = 14522
CANON = "406943897aba300b8f0ad354eca653e3"


def preflight(inst_dir: Path) -> bool:
    dll = inst_dir / "libra2yrcpp.dll"
    md5 = hashlib.md5(dll.read_bytes()).hexdigest() if dll.exists() else "?"
    bad = [p.pid for p in psutil.process_iter(["exe"])
           if "gamemd" in ((p.info.get("exe") or "").lower())
           and str(inst_dir).lower() in (p.info.get("exe") or "").lower()]
    print("PROBE_PREFLIGHT dll=%s bad=%s" % (md5 == CANON, bad), flush=True)
    return md5 == CANON and not bad


async def main() -> int:
    inst_dir = AI / "instances" / INST
    if not preflight(inst_dir):
        return 2
    gm = GameManager(game_dir=inst_dir, ws_port=WS)
    M = None
    try:
        gm.stop_game()
        gm.start_game(wait=False)
        M = ExManager(address="127.0.0.1", port=WS, poll_frequency=10)
        M.start()
        if not await wait_for_match_async(timeout=90, manager=M):
            print("PROBE_FAIL no match", flush=True)
            return 1
        await asyncio.sleep(2)
        s = M.state.s
        me = T.my_house(s)
        names = {int(t.pointer_self): str(t.name)
                 for t in M.state.query_type_class(p=".+")}
        own = [o for o in s.objects
               if int(o.pointer_house) == int(me.self) and o.on_map
               and not o.in_limbo]
        mcv = next(o for o in own if "construction vehicle" in
                   names.get(int(o.pointer_technotypeclass), "").lower())
        cx, cy = int(mcv.coordinates.x // 256), int(mcv.coordinates.y // 256)
        others = [o for o in own if int(o.pointer_self) != int(mcv.pointer_self)]

        def offsets():
            return [(names.get(int(o.pointer_technotypeclass), "?"),
                     int(o.coordinates.x // 256) - cx,
                     int(o.coordinates.y // 256) - cy) for o in others]

        def inside(off):
            return abs(off[1]) <= 1 and abs(off[2]) <= 1

        off0 = offsets()
        print("PROBE_MCV cell=(%d,%d) units=%d inside=%d %s"
              % (cx, cy, len(others), sum(inside(o) for o in off0),
                 off0), flush=True)

        if os.environ.get("SKIP_MOVE") != "1":
            picks = others[:2]
            cells = [(cx - 1, cy - 1), (cx + 1, cy + 1)]
            for o, cell in zip(picks, cells):
                await asyncio.wait_for(M.M.unit_order(
                    objects=[o], action=ra2yr.UNIT_ACTION_MOVE,
                    coordinates=P.array2coord(
                        np.array([cell[0] * 256, cell[1] * 256, 0]))),
                    timeout=20)
                print("PROBE_ORDER unit=%s -> (%d,%d)"
                      % (names.get(int(o.pointer_technotypeclass), "?"),
                         cell[0], cell[1]), flush=True)
            await asyncio.sleep(6)
            off1 = offsets()
            print("PROBE_AFTER_MOVE inside=%d %s"
                  % (sum(inside(o) for o in off1), off1), flush=True)

        print("PROBE_DEPLOY pressing deploy ...", flush=True)
        await asyncio.wait_for(M.M.deploy(mcv), timeout=20)
        await asyncio.sleep(6)
        s = M.state.s
        bld = [o for o in s.objects
               if int(o.pointer_house) == int(me.self)
               and T.is_building(o) and o.on_map and not o.in_limbo]
        print("PROBE_RESULT bld=%d %s"
              % (len(bld),
                 [(names.get(int(o.pointer_technotypeclass), "?"),
                   int(o.coordinates.x // 256), int(o.coordinates.y // 256))
                  for o in bld]), flush=True)
        return 0
    finally:
        if M is not None:
            try:
                await M.stop()
            except Exception:
                pass
        gm.stop_game()
        print("PROBE_CLEANUP done", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
