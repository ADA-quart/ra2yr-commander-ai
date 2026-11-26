"""Dump the buildable-object table (prerequisites / tech level / cost) from the
live game, and print it as a human-readable tech tree.

This is more accurate than any wiki: the values come straight from the game's
TypeClass records. Prerequisites are array_index values of other types.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.manager import Manager                             # noqa: E402
from ra2yrproto import ra2yr                                    # noqa: E402


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    import subprocess
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    M = Manager(address="127.0.0.1", port=port)
    M.poll_frequency = 5
    M.start()
    try:
        if not await wait_for_match_async(timeout=90, manager=M):
            print("FAIL: match did not start")
            return 1
        me = M.state.current_player()
        print(f"player faction = {me.faction!r}  (side/name={me.name!r})")

        types = list(M.state.query_type_class(p=".+"))
        print(f"total type classes: {len(types)}")

        by_index = {t.array_index: t.name for t in types}
        buildings = [t for t in types
                     if t.type == ra2yr.ABSTRACT_TYPE_BUILDINGTYPE]
        print(f"building types: {len(buildings)}\n")

        # only buildings that are plausibly buildable by a player
        interesting = [t for t in buildings
                       if t.cost > 0 and t.cost < 5000 and t.build_limit > 0]
        interesting.sort(key=lambda t: (t.tech_level, t.cost))
        # build_category tells us WHICH sidebar tab an object belongs to
        # (structure / defense / infantry / vehicle / aircraft / naval ...).
        # That is the single most useful field for "understand the build rules".
        cat_name = {v: k for k, v in
                    ra2yr.BuildCategory.items()} if hasattr(ra2yr, "BuildCategory") else {}
        print(f"{'name':<40} {'cat':<12} {'cost':>6} {'tech':>4} "
              f"{'limit':>10} {'power':>6}")
        print("-" * 100)
        for t in interesting:
            cat = cat_name.get(t.build_category, str(t.build_category))
            lim = "-" if t.build_limit > 1_000_000 else str(t.build_limit)
            print(f"{t.name[:40]:<40} {cat:<12} {t.cost:>6} {t.tech_level:>4} "
                  f"{lim:>10} {t.power_drain:>6}")
        print("\n=== category histogram ===")
        from collections import Counter
        hist = Counter(cat_name.get(t.build_category, str(t.build_category))
                       for t in buildings if t.cost > 0)
        for k, v in hist.most_common():
            print(f"  {k:<24} {v}")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
