"""Export the REAL build dependency graph from the live game.

Key insight: `prerequisites` are indexes into the game's [BuildingTypes]
array, NOT into the flat list of all type classes (that is why an earlier
version showed "power plant requires an infantry unit"). So we sort building
types by their array_index first, then map prerequisite numbers through that.

Output: for every player-buildable structure, its prerequisites by name, plus
the reverse index (what each structure unlocks).
"""
import asyncio
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.game_manager import GameManager, wait_for_match_async  # noqa: E402
from pyra2yr.manager import Manager                             # noqa: E402
from ra2yrproto import ra2yr                                    # noqa: E402


async def main(port: int) -> int:
    gm = GameManager()
    gm.ensure_tunnel()
    gm.stop_game()
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    M = Manager(address="127.0.0.1", port=port, poll_frequency=5)
    M.start()
    try:
        if not await wait_for_match_async(timeout=120, manager=M):
            print("FAIL: no match")
            return 1

        types = list(M.state.query_type_class(p=".+"))
        buildings = sorted(
            [t for t in types if t.type == ra2yr.ABSTRACT_TYPE_BUILDINGTYPE],
            key=lambda t: t.array_index)
        print(f"total types={len(types)} building types={len(buildings)}")
        print("first 12 building array_index order:")
        for t in buildings[:12]:
            print(f"   [{t.array_index}] {t.name}")

        # Hypothesis: array_index of a BuildingType IS its [BuildingTypes] slot.
        slot = {t.array_index: t.name for t in buildings}
        print("\n=== prerequisites resolved via BuildingTypes slots ===")
        unresolved = 0
        edges = defaultdict(list)          # prereq -> [what it unlocks]
        rows = []
        for t in buildings:
            if t.cost <= 0 or t.build_limit == 0:
                continue
            names = []
            for p in t.prerequisites:
                if p < 0:
                    continue
                n = slot.get(p)
                if n is None:
                    unresolved += 1
                    n = f"?{p}"
                names.append(n)
                if not n.startswith("?"):
                    edges[n].append(t.name)
            rows.append((t.name, t.cost, t.tech_level, names))

        print(f"unresolved prerequisite slots: {unresolved}")
        print(f"\n{'building':<40} {'cost':>6} {'tech':>4}  requires")
        print("-" * 110)
        for name, cost, tech, names in sorted(rows, key=lambda r: (r[2], r[1])):
            print(f"{name[:40]:<40} {cost:>6} {tech:>4}  "
                  f"{', '.join(names)[:52] if names else '-'}")

        print("\n=== reverse index: what each structure unlocks ===")
        for prereq, unlocks in sorted(edges.items(),
                                      key=lambda kv: -len(kv[1]))[:20]:
            print(f"\n{prereq}  ->  {len(unlocks)} things")
            print("   " + ", ".join(u[:28] for u in unlocks[:10]))
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
