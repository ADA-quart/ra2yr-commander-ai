"""Opening must not wait on limbo *units*, and a lost opening must end the run.

r27a env5 (2026-10-24) burned 2000 opening steps on ``waiting for placement``
with an empty ``_place_attempts``: the pending test counted any own object in
limbo, but ``place_pending`` only ever places buildings, so a single stranded
infantry pinned the whole build order.  The same run then lost its con-yard and
sat on ``deploy_mcv: RuntimeError`` until the 4000-step budget ran out with no
teacher step and no verdict.

All CPU: fake objects with the engine's own abstract-type constant.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import env.ra2_types as rt                                # noqa: E402
from env.ra2_env import (OPENING_DEAD_STREAK, opening_blocked,  # noqa: E402
                         opening_dead)

BLDG = rt._proto.ABSTRACT_TYPE_BUILDING
UNIT = BLDG + 1
ME = 4242
THEM = 9999


class Obj:
    def __init__(self, house, limbo=1, on_map=0, building=False):
        self.pointer_house = house
        self.in_limbo = limbo
        self.on_map = on_map
        self.object_type = BLDG if building else UNIT


class House:
    def __init__(self, ptr):
        self.self = ptr


def main() -> int:
    me = House(ME)

    # 1. A stranded own infantry is not a pending building.
    assert not opening_blocked([Obj(ME, building=False)], me)
    # 2. An own building waiting for its place click is.
    assert opening_blocked([Obj(ME, building=True)], me)
    # 3. The enemy's pending buildings are not ours to place.
    assert not opening_blocked([Obj(THEM, building=True)], me)
    # 4. A delivered building is no longer pending.
    assert not opening_blocked([Obj(ME, limbo=0, on_map=1, building=True)], me)
    # 5. Mixed set: one own pending building still blocks.
    assert opening_blocked([Obj(ME), Obj(THEM, building=True),
                            Obj(ME, building=True)], me)

    # 6. The dead-opening streak only fires after the tolerance.
    assert not opening_dead(0)
    assert not opening_dead(OPENING_DEAD_STREAK - 1)
    assert opening_dead(OPENING_DEAD_STREAK)

    print("TEST_OPENING_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
