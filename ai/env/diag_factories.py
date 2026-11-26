"""Diagnose the building pipeline: are factories reporting 'completed' and can
we place the finished building? This is what decides whether a construction
ever becomes a real building on the map."""
import asyncio
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from env import ra2_types as T                                   # noqa: E402
from pyra2yr.test_util import ExManager                          # noqa: E402


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    M = ExManager(address="127.0.0.1", port=port, poll_frequency=10)
    M.start()
    try:
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: no match")
            return 1
        await asyncio.sleep(3)
        print("deploying MCV ...")
        await asyncio.wait_for(M.deploy_mcv(), timeout=40)
        await asyncio.sleep(3)

        power = T.find_type(M.state, r"Allied\s+Power\s+Plant")
        print("power type:", power.name if power else None, "cost", power.cost if power else "-")
        print("ordering power plant ...")
        r = await asyncio.wait_for(M.M.start_production(power), timeout=10)
        print("  start_production code:", r.result_code, repr(r.error_message))

        for i in range(60):
            await asyncio.sleep(2.0)
            s = M.state.s
            me = T.my_house(s)
            try:
                facs = list(M.state.query_factories(h=me))
            except Exception as e:
                print(f"[{i}] query_factories failed: {type(e).__name__} {e}")
                continue
            info = []
            for f in facs:
                try:
                    fo = f.get()
                    if fo is None:
                        continue
                    obj = f.object.get() if f.object else None
                    info.append(f"completed={fo.completed} "
                                f"obj={'yes' if obj else 'no'} "
                                f"on_map={getattr(obj,'on_map',None)}")
                except Exception as e:
                    info.append(f"err {type(e).__name__}")
            of_type = [o for o in s.objects
                       if o.pointer_house == me.self
                       and o.pointer_technotypeclass == power.pointer_self]
            n_onmap = sum(1 for o in of_type if o.on_map)
            n_limbo = sum(1 for o in of_type if o.in_limbo)
            print(f"[{i}] factories={len(facs)} {info} | power onmap={n_onmap} "
                  f"limbo={n_limbo} | money={me.money}")
            if n_onmap > 0:
                print(f"SUCCESS: power plant placed after {i*2}s")
                return 0
            if n_limbo > 0 and i % 5 == 0:
                print("    -> building is IN LIMBO (waiting to be placed)")
            # try placing whenever something is completed
            for f in facs:
                try:
                    fo = f.get()
                    if fo is None or not fo.completed:
                        continue
                    obj = f.object.get()
                    from pyra2yr.util import array2coord
                    import numpy as np
                    cy = T.my_conyard(s, M.state)
                    base = np.array([cy.coordinates.x, cy.coordinates.y, 0], float)
                    spots = await asyncio.wait_for(
                        M.get_place_locations(base, obj, 9, 9), timeout=8)
                    print(f"    spots available: {len(spots) if spots is not None else 0}")
                    if spots is None or len(spots) == 0:
                        continue
                    d = np.sum((spots - base) ** 2, axis=1)
                    best = spots[int(np.argmax(d))]
                    pr = await asyncio.wait_for(
                        M.M.place_building(building=obj,
                                           coordinates=array2coord(best)),
                        timeout=6)
                    print(f"    place_building code={pr.result_code} "
                          f"err={pr.error_message!r}")
                except Exception as e:
                    print(f"    place attempt failed: {type(e).__name__} {e}")
        print("FAIL: building never appeared")
        return 1
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
