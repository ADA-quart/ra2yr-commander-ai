"""Does the engine agree that MCV deployment depends on terrain, and on what?

`基地车部署是要看地形的` (2026-10-24).  The teacher's rescue rule presses DEPLOY
wherever the MCV happens to stand; build5 env3 measured 260 such presses and no
yard.  The engine's own answer to "may this building go here" is the DLL's
PlaceQuery (`Passes_Proximity_Check` + `BuildingTypeClass_CanPlaceHere`,
vendor/ra2yrcpp-src/src/commands_yr.cpp:182).  This probe asks it, with a lone
MCV and zero own buildings on the map:

  1. 21x21 cells around the MCV, for GACNST and for GAPOWR (different
     footprints), printed as a grid so the engine's rule is visible;
  2. deploy at the MCV's own cell and check a yard appears;
  3. the same query around the yard, where proximity has something to attach
     to.

Read-only on the game: the match is a throwaway on env1, killed in `finally`.
"""
import asyncio
import hashlib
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

INST = "env1"
WS = 14522
CANON = "406943897aba300b8f0ad354eca653e3"
HALF = 10


def preflight(inst_dir: Path) -> bool:
    dll = inst_dir / "libra2yrcpp.dll"
    md5 = hashlib.md5(dll.read_bytes()).hexdigest() if dll.exists() else "?"
    bad = []
    for p in psutil.process_iter(["exe"]):
        exe = (p.info.get("exe") or "").lower()
        if "gamemd" in exe and str(inst_dir).lower() in exe:
            bad.append(p.pid)
    print("PROBE_PREFLIGHT dll=%s canon=%s bad_procs=%s"
          % (md5 == CANON, md5[:12], bad), flush=True)
    return md5 == CANON and not bad


async def query(M, tc_ptr: int, house_ptr: int, cx: int, cy: int,
                half: int = HALF):
    """Approved anchor cells in a (2*half+1)^2 window, as relative offsets."""
    offs = [(dx, dy) for dy in range(-half, half + 1)
            for dx in range(-half, half + 1)]
    coords = [P.array2coord(np.array([(cx + dx) * 256, (cy + dy) * 256, 0]))
              for dx, dy in offs]
    res = await asyncio.wait_for(
        M.M.place_query(type_class=tc_ptr, house_class=house_ptr,
                        coordinates=coords), timeout=20)
    got = set()
    for c in res.coordinates:
        got.add((int(round(c.x / 256.0)) - cx, int(round(c.y / 256.0)) - cy))
    return got, len(offs)


def draw(got, half: int, center=(0, 0)) -> None:
    for dy in range(-half, half + 1):
        row = []
        for dx in range(-half, half + 1):
            if (dx, dy) == center:
                row.append("M" if center in got else "m")
            else:
                row.append("#" if (dx, dy) in got else ".")
        print("    " + "".join(row), flush=True)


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
        own = [o for o in s.objects
               if int(o.pointer_house) == int(me.self)]
        print("PROBE_STATE house=%d objects=%d bld=%d"
              % (int(me.self), len(own),
                 sum(1 for o in own if T.is_building(o))), flush=True)

        names = {int(t.pointer_self): str(t.name)
                 for t in M.state.query_type_class(p=".+")}
        mcv = next(o for o in own if "construction vehicle" in
                   names.get(int(o.pointer_technotypeclass), "").lower())
        cx, cy = int(mcv.coordinates.x // 256), int(mcv.coordinates.y // 256)
        print("PROBE_MCV ptr=0x%x type=%s cell=(%d,%d) mission=%d"
              % (int(mcv.pointer_self),
                 names.get(int(mcv.pointer_technotypeclass), "?"),
                 cx, cy, int(mcv.current_mission)), flush=True)

        yards = list(M.state.query_type_class(p=r"Allied\s+Construction\s+Yard"))
        powers = list(M.state.query_type_class(p=r"Allied\s+Power\s+Plant"))
        for label, tcs in (("GACNST", yards), ("GAPOWR", powers)):
            tc = tcs[0]
            got, n = await query(M, int(tc.pointer_self),
                                 int(mcv.pointer_house), cx, cy)
            print("PROBE_QUERY %s cells=%d approved=%d" % (label, n, len(got)),
                  flush=True)
            draw(got, HALF)

        print("PROBE_DEPLOY pressing deploy at the MCV's own cell ...",
              flush=True)
        await asyncio.wait_for(M.M.deploy(mcv), timeout=20)
        await asyncio.sleep(6)
        s = M.state.s
        bld = [o for o in s.objects
               if int(o.pointer_house) == int(me.self)
               and T.is_building(o) and o.on_map and not o.in_limbo]
        print("PROBE_DEPLOY_RESULT bld=%d %s"
              % (len(bld),
                 [(names.get(int(o.pointer_technotypeclass), "?"),
                   int(o.coordinates.x // 256), int(o.coordinates.y // 256))
                  for o in bld]), flush=True)
        if bld:
            y = bld[0]
            yx, yy = int(y.coordinates.x // 256), int(y.coordinates.y // 256)
            got, n = await query(M, int(yards[0].pointer_self),
                                 int(y.pointer_house), yx, yy)
            print("PROBE_QUERY_AFTER_YARD GACNST cells=%d approved=%d "
                  "center=(%d,%d)" % (n, len(got), yx, yy), flush=True)
            draw(got, HALF)
        return 0
    finally:
        if M is not None:
            try:
                M.stop()
            except Exception:
                pass
        gm.stop_game()
        print("PROBE_CLEANUP done", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
