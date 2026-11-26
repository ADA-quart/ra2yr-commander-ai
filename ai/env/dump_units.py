"""Export every unit/object's data table: cost, HP, armor class, speed,
weapon pointers, prerequisites, owner flags.

This is what the agent needs to reason about "which unit is worth building"
(the user's "价格/伤害/性价比/攻击类型" question). The API exposes the type
records directly - no guessing required.
"""
import asyncio
import subprocess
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
    subprocess.Popen([str(gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                      "-SPAWN", "-CD", "-LOG"], cwd=str(gm.game_dir),
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    M = Manager(address="127.0.0.1", port=port, poll_frequency=5)
    M.start()
    try:
        if not await wait_for_match_async(timeout=120, manager=M):
            print("FAIL: no match")
            return 1
        # The TypeClass table arrives with the "initial game state" message,
        # which is only requested once a frame is seen - wait for it.
        for _ in range(120):
            if M.state.sc.has_initials():
                break
            await asyncio.sleep(0.5)
        else:
            print("FAIL: type table never loaded")
            return 1
        types = list(M.state.query_type_class(p=".+"))
        print(f"total type classes: {len(types)}")
        # which fields does a TechnoTypeClass actually expose?
        sample = next(t for t in types if t.name == "Grizzly Battle Tank")
        print("\n=== sample: Grizzly Battle Tank (all fields) ===")
        for f, v in sample.ListFields():
            print(f"   {f.name} = {v}")

        print("\n=== combat-relevant fields available in the API ===")
        names = {f.name for f in ra2yr.ObjectTypeClass.DESCRIPTOR.fields}
        print(sorted(names))

        print("\n=== player-buildable units: cost / HP / armor / naval / def ===")
        # Type-class enums (verified against ra2yrproto):
        #   UNITTYPE=40 (vehicles), INFANTRYTYPE=16, AIRCRAFTTYPE=3,
        #   BUILDINGTYPE=7, WEAPONTYPE=49, WARHEADTYPE=50
        unit_kinds = {ra2yr.ABSTRACT_TYPE_UNITTYPE,
                      ra2yr.ABSTRACT_TYPE_INFANTRYTYPE,
                      ra2yr.ABSTRACT_TYPE_AIRCRAFTTYPE}
        print(f"{'name':<36} {'cost':>6} {'hp':>6} {'armor':>6} "
              f"{'naval':>6} {'def':>5} {'tech':>5}")
        print("-" * 90)
        rows = []
        for t in sorted(types, key=lambda x: (x.cost, x.name)):
            if t.cost <= 0 or t.build_limit == 0:
                continue
            if t.type not in unit_kinds:
                continue
            rows.append(t)
        for t in rows:
            print(f"{t.name[:36]:<36} {t.cost:>6} {t.strength:>6} "
                  f"{t.armor_type:>6} {str(t.naval):>6} "
                  f"{str(t.is_base_defense):>5} {t.tech_level:>5}")
        print(f"\n({len(rows)} buildable units)")

        # --- weapons / warheads: damage + attack type -------------------
        print("\n=== weapon types (damage / attack class) ===")
        weapons = [t for t in types if t.type == ra2yr.ABSTRACT_TYPE_WEAPONTYPE]
        print(f"WEAPONTYPE count = {len(weapons)}")
        if weapons:
            w = weapons[0]
            print("sample weapon fields:")
            for f, v in w.ListFields():
                print(f"   {f.name} = {v}")
        warheads = [t for t in types if t.type == ra2yr.ABSTRACT_TYPE_WARHEADTYPE]
        print(f"\nWARHEADTYPE count = {len(warheads)}")
        if warheads:
            w = warheads[0]
            print("sample warhead fields:")
            for f, v in w.ListFields():
                print(f"   {f.name} = {v}")
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass


if __name__ == "__main__":
    p = int(sys.argv[1]) if len(sys.argv) > 1 else 14521
    sys.exit(asyncio.run(main(p)))
