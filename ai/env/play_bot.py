"""Player-seat scripted AI (attach mode) - keeps BOTH sides of the bridge match alive.

Attaches to the RUNNING original-YR bridge match (pyra2yr ws) and plays the
local player house like a scripted human:
    MCV deploy -> build order (power/refinery/barracks/war factory/pillbox/radar)
    -> continuous tank+infantry production -> defend base -> push enemy base.

The opponent AI house is driven by the in-game AI economy + ai_bridge/ai_brain
tactics, so the game window shows a real two-sided match.

Unlike build_bot.py this never restarts the game - it only drives player_0 of
the live match.

Usage:
    python -u env/play_bot.py [minutes] [port]
"""
import asyncio
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pyra2yr.test_util import ExManager      # noqa: E402
from pyra2yr.util import coord2array         # noqa: E402
from ra2yrproto import ra2yr as proto        # noqa: E402

# (buildable key, regex on type name, target count)
BUILD_PLAN = [
    ("power",       r"Power\s+Plant",      1),
    ("refinery",    r"Ore\s+Refinery",     1),
    ("barracks",    r"Barracks",           1),
    ("power",       r"Power\s+Plant",      2),
    ("war_factory", r"War\s+Factory",      1),
    ("pillbox",     r"Pill\s+Box",         2),
    ("radar",       r"Airforce\s+Command", 1),
    ("lab",         r"Battle\s+Lab",       1),
    ("patriot",     r"Patriot",            2),
    ("refinery",    r"Ore\s+Refinery",     2),
    ("purifier",    r"Ore\s+Purifier",     1),
    ("chronosphere", r"Chronosphere",      1),
    ("weather",     r"Weather\s+Control",  1),
    ("war_factory", r"War\s+Factory",      2),
]
TANK_PATTERNS = [r"Grizzly\s+Battle\s+Tank", r"Battle\s+Tank"]
INF_PATTERNS = [r"^G\.I\.$", r"Guardian"]

CELL = 256
DEFEND_R = 22 * CELL      # enemy this close to the base -> defend
RALLY_R = 8 * CELL        # peacetime rally offset from the con-yard
ATTACK_MIN = 10           # units needed before pushing the enemy base
UNIT_CAP = 18
MINERS = 3                # keep at least this many ore miners running


def find_tc(M, patterns):
    """First type class whose name matches one of the regexes (ordered)."""
    for p in patterns:
        rx = re.compile(p, re.I)
        for t in M.state.query_type_class(p=".+"):
            if rx.search(t.name):
                return t
    return None


def dist(a, b):
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


async def main(port: int, minutes: float) -> int:
    M = ExManager(address="127.0.0.1", port=port, poll_frequency=10)
    M.start()
    print("=== player-seat bot (attach mode) ===", flush=True)
    fails = {}
    last_rally = 0.0
    last_status = 0.0
    produced = 0
    try:
        while True:                      # wait for a live match
            s = M.state.s
            if s is not None and s.current_frame > 0:
                break
            await asyncio.sleep(1)
        print("[P2] attached frame=%d (waiting for base)" % s.current_frame,
              flush=True)

        t0 = time.time()
        while time.time() - t0 < minutes * 60:
            s = M.state.s
            if s is None or s.current_frame == 0:
                print("[P2] match over", flush=True)
                break
            me = next((h for h in s.houses if h.current_player), None)
            if me is None:
                await asyncio.sleep(1)
                continue
            if me.defeated:
                print("[P2] defeated", flush=True)
                break

            bt = M.buildable_types
            cys = list(M.state.query_objects(t=bt.conyard, h=me))
            if not cys:                  # base not deployed yet
                mcvs = list(M.state.query_objects(t=bt.mcv, h=me))
                if mcvs:
                    try:
                        await asyncio.wait_for(M.deploy_mcv(), timeout=30)
                        print("[P2] MCV deployed", flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("[P2] deploy failed:", type(e).__name__, flush=True)
                if time.time() - last_status > 20:
                    last_status = time.time()
                    print("[P2] no con-yard yet (mcv=%d)" % len(mcvs), flush=True)
                await asyncio.sleep(2)
                continue
            cy = cys[0].get()
            coords = coord2array(cy.coordinates)

            def bcount(rx, _me=me):
                tc = find_tc(M, [rx])
                if tc is None:
                    return 0
                return len(list(M.state.query_objects(t=tc, h=_me)))

            mine = [o for o in s.objects if o.on_map and o.pointer_house == me.self]
            my_units = [o for o in mine if not o.deployed and o.health < 900]

            started = False

            # --- 1) build order ------------------------------------------
            tmap = {"power": bt.power, "refinery": bt.refinery,
                    "barracks": bt.barracks, "war_factory": bt.war_factory,
                    "radar": bt.radar,
                    "pillbox": find_tc(M, [r"Pill\s+Box", r"Sentry\s+Gun"]),
                    "lab": bt.battle_lab,
                    "patriot": find_tc(M, [r"Patriot", r"Flak\s+Cannon"]),
                    "purifier": find_tc(M, [r"Ore\s+Purifier"]),
                    "chronosphere": find_tc(M, [r"Chronosphere",
                                                r"Iron\s+Curtain"]),
                    "weather": find_tc(M, [r"Weather\s+Control",
                                           r"Nuclear\s+(Missile\s+)?Silo"])}
            for key, rx, want in BUILD_PLAN:
                if fails.get(key, 0) >= 6:
                    continue
                if bcount(rx) < want:
                    t = tmap.get(key)
                    if t is None:
                        continue
                    try:
                        print("[P2] start " + key, flush=True)
                        await asyncio.wait_for(M.produce_and_place(t, coords),
                                               timeout=120)
                        print("[P2] built " + key, flush=True)
                    except Exception as e:  # noqa: BLE001
                        fails[key] = fails.get(key, 0) + 1
                        print("[P2] " + key + " failed:", type(e).__name__,
                              flush=True)
                    started = True
                    break

            # --- 2) unit production --------------------------------------
            if not started and len(my_units) < UNIT_CAP:
                tc = None
                miner_tc = find_tc(M, [r"Chrono\s+Miner", r"War\s+Miner"])
                miners_now = (len(list(M.state.query_objects(t=miner_tc, h=me)))
                              if miner_tc is not None else 0)
                if (miner_tc is not None and bcount(r"War\s+Factory") >= 1
                        and miners_now < MINERS):
                    tc = miner_tc
                elif bcount(r"War\s+Factory") >= 1 and (produced % 3) != 2:
                    pats = TANK_PATTERNS
                    if bcount(r"Battle\s+Lab") >= 1:
                        pats = [r"Mirage\s+Tank", r"Prism\s+Tank"] + pats
                    tc = find_tc(M, pats)
                if tc is None and bcount(r"Barracks") >= 1:
                    tc = find_tc(M, INF_PATTERNS)
                if tc is None and bcount(r"War\s+Factory") >= 1:
                    tc = find_tc(M, TANK_PATTERNS)
                if tc is not None:
                    try:
                        await asyncio.wait_for(M.produce_unit(tc), timeout=90)
                        produced += 1
                        print("[P2] unit ready: %s (#%d)" % (tc.name, produced),
                              flush=True)
                    except Exception as e:  # noqa: BLE001
                        print("[P2] train failed:", type(e).__name__, flush=True)
                        await asyncio.sleep(2)
                    started = True

            # --- 3) combat / rally ---------------------------------------
            real = {h.self for h in s.houses
                    if h.name not in ("Neutral", "Special") and not h.defeated}
            enemies = [o for o in s.objects if o.on_map
                       and o.pointer_house in real and o.pointer_house != me.self]
            cx = (coords[0], coords[1])
            target = None
            mode = ""
            if enemies:
                ens = [(e, dist((e.coordinates.x, e.coordinates.y), cx))
                       for e in enemies]
                near = [(e, d) for e, d in ens if d < DEFEND_R]
                if near:
                    target = min(near, key=lambda p: p[1])[0].coordinates
                    mode = "defend"
                elif len(my_units) >= ATTACK_MIN:
                    ebs = [(e, d) for e, d in ens if e.deployed]
                    pool = ebs or ens
                    target = min(pool, key=lambda p: p[1])[0].coordinates
                    mode = "push"
            if target is not None and my_units:
                try:
                    await asyncio.wait_for(
                        M.M.attack_move(objects=my_units, coordinates=target),
                        timeout=5)
                    print("[P2] %s: %d units -> (%d,%d)"
                          % (mode, len(my_units), target.x, target.y), flush=True)
                except Exception as e:  # noqa: BLE001
                    print("[P2] order failed:", type(e).__name__, flush=True)
            elif my_units and time.time() - last_rally > 8:
                r = proto.Coordinates(x=int(coords[0]) + RALLY_R,
                                      y=int(coords[1]), z=0)
                try:
                    await asyncio.wait_for(
                        M.M.attack_move(objects=my_units, coordinates=r),
                        timeout=5)
                    last_rally = time.time()
                    print("[P2] rally %d units" % len(my_units), flush=True)
                except Exception:  # noqa: BLE001
                    pass

            if time.time() - last_status > 30:
                last_status = time.time()
                nb = sum(bcount(v) for v in
                         (r"Power\s+Plant", r"Ore\s+Refinery", r"Barracks",
                          r"War\s+Factory"))
                print("[P2] status: frame=%d buildings~%d units=%d credits?"
                      % (s.current_frame, nb, len(my_units)), flush=True)

            await asyncio.sleep(2)

        print("=== player-seat bot finished ===", flush=True)
        return 0
    finally:
        try:
            await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    mins = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
    prt = int(sys.argv[2]) if len(sys.argv) > 2 else 14521
    sys.exit(asyncio.run(main(prt, mins)))
