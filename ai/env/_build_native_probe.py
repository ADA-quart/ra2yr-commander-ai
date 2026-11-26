"""Native BUILD probe: does a building order ever reach queue -> limbo -> map?

Measured 2026-10-22 (dagger_mob1, 4 instances): across 1100+ decisions the owned
building list only ever *shrank* (5 -> 1), `DAGGER_PLACED` never printed once and
the limbo count stayed 0, while 8 `build-role` presses reported ok=True.  The
same ring buys infantry fine, so the question is which of the three links in the
building chain is dead: the produce order, the finished-building limbo object, or
placement.  This probe presses one named building on a schedule and prints the
full adapter answer, the raw factory rows, every limbo object on the map and the
placement attempt bookkeeping, so one episode names the dead link.

Usage:
    python -u env/_build_native_probe.py --instance env1 --map dry_heat \
        --steps 250 --building "Service Depot"
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.commander_contract import (CommandMode, CommanderAction,  # noqa: E402
                                    GroupMode, QueueKind)
from env.eval_commander_bc import (catalog_from_state, set_handicap,  # noqa: E402
                                   set_key, set_units)
from env import ra2_types as T  # noqa: E402
from env.native_commander_adapter import (OBJECT_IN_LIMBO,  # noqa: E402
                                          NativeCommanderAdapter)
from env.ra2_env import RA2Env  # noqa: E402


def limbo_rows(base, names) -> list:
    objs = base._objects
    if not objs.size:
        return []
    out = []
    for slot in np.flatnonzero((objs[:, 6] & OBJECT_IN_LIMBO) != 0):
        out.append("%s:h%s:%s" % (int(slot), int(objs[slot, 2]),
                                  names.get(int(objs[slot, 1]), "?")))
    return out


def own_limbo_rows(base, names) -> list:
    objs = base._objects
    if not objs.size:
        return []
    own = int(base._own_house)
    out = []
    for slot in np.flatnonzero((objs[:, 6] & OBJECT_IN_LIMBO) != 0):
        if int(objs[slot, 2]) == own:
            out.append("%s:%s" % (int(slot),
                                  names.get(int(objs[slot, 1]), "?")))
    return out


def limbo_building(executor, own: int):
    """The finished-but-unplaced building of our house, as ``place_pending``
    sees it: a factory row whose object carries ``in_limbo``."""
    try:
        factories = list(executor.sm.query_factories(h=own))
    except Exception:  # noqa: BLE001
        return None
    for fac in factories:
        try:
            if fac.get() is None:
                continue
            obj = fac.object.get()
            if obj is not None and obj.in_limbo and T.is_building(obj):
                return obj
        except Exception:  # noqa: BLE001
            continue
    return None


def grpc_limbo_building(gs, own: int):
    """The same question asked of the gRPC state.

    buildprobe7 (2026-10-22) caught the two representations disagreeing: the
    shared-memory object table reports ``fs_limbo=[]`` for the whole episode
    while the gRPC state carries the finished depot
    (``own_limbo=[(289207344, 'Allied Service Depot', 0, 6)]``).  The ring only
    needs the pointer, so the gRPC answer is enough to press the button -- the
    13 ``PROBE_SHM skip limbo_obj=False`` lines were the probe's own blindness,
    not the game's, and they voided every arm of that batch.
    """
    for o in gs.objects:
        if (int(o.pointer_house) == own and int(o.in_limbo)
                and not int(o.on_map) and T.is_building(o)):
            return o
    return None


def event_rows(gs) -> list:
    """Every Place/Produce event in both queues, with the engine's own verdict
    bit ``is_executed``.  ``StateContext::add_event`` returns OK for a Place
    event as soon as it is in the OutList, so ``result_code == 0`` only proves
    the queueing - buildprobe4 (2026-10-22) measured 7 accepted placements per
    episode with ``bld=5`` and no credit ever leaving the bank, which leaves
    exactly two places for the order to die: the queue or the handler."""
    out = []
    for label, lst in (("O", gs.out_list), ("D", gs.do_list)):
        for ev in lst:
            t = int(ev.event_type)
            if t not in (11, 14, 18):        # Place / Produce / SpecialPlace
                continue
            detail = ""
            if t in (11, 18) and ev.HasField("place"):
                p = ev.place
                detail = ":rt%d/hp%d@(%d,%d)" % (int(p.rtti_type), int(p.heap_id),
                                                 int(p.location.x),
                                                 int(p.location.y))
            out.append("%s:t%d:x%d:h%d:f%d%s" % (label, t, int(ev.is_executed),
                                                 int(ev.house_index),
                                                 int(ev.frame), detail))
    return out


def factory_rows(base, names) -> list:
    snap = base.snapshot
    fac = np.asarray(snap.get("factories",
                              np.zeros((0, 8), dtype=np.uint32)),
                     dtype=np.uint32)
    queue = np.asarray(snap.get("factory_queue",
                                np.zeros((0, 4), dtype=np.uint32)),
                       dtype=np.uint32)
    if fac.size == 0:
        return []
    # The object column holds an instance pointer; naming it needs the type
    # pointer the object table carries for that instance.
    objs = base._objects
    type_of = {}
    if objs.size:
        for self_ptr, type_ptr in zip(objs[:, 0], objs[:, 1]):
            type_of[int(self_ptr)] = int(type_ptr)
    out = []
    for i, row in enumerate(fac):
        if not int(row[0]) and not int(row[1]):
            continue
        kind = names.get(type_of.get(int(row[1]), int(row[1])), hex(int(row[1])))
        pending = []
        if i < len(queue):
            for type_ptr in queue[i]:
                type_ptr = int(type_ptr)
                if type_ptr:
                    pending.append(names.get(type_ptr, hex(type_ptr)))
        # Shared-memory layout is owner, object, progress, flags, queue[4].
        out.append("o%s:i%s(%s):p%s:f%s:q[%s]"
                   % (int(row[0]), int(row[1]), kind, int(row[2]), int(row[3]),
                      ",".join(pending)))
    return out


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--map", default="dry_heat")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--press-every", type=int, default=10)
    ap.add_argument("--building", default="Service Depot")
    ap.add_argument("--shm-place", type=int, default=0,
                    help="0 = the normal training path (place_pending), "
                         "1 = push the building onto the shared-memory ring, "
                         "2 = one direct gRPC place_building per cell; both 1 "
                         "and 2 use only cells the engine's own PlaceQuery "
                         "approved")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    args = ap.parse_args()

    inst = AI / "instances" / args.instance
    digits = "".join(c for c in args.instance if c.isdigit())
    port = args.port or (14521 + int(digits) if digits else 14648)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    env = None
    try:
        import pyra2yr
        name = args.map if args.map.endswith(".map") else args.map + ".map"
        src = Path(pyra2yr.__file__).resolve().parent / "data" / name
        if not src.is_file():
            print("PROBE_MAP_MISSING %s" % src, flush=True)
            return 2
        spawnmap = inst / "spawnmap.ini"
        spawnmap.write_bytes(src.read_bytes())
        scenario = set_units(original, args.units)
        scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
        scenario = set_key(scenario, "AIDifficulty", str(args.ai_difficulty))
        scenario = set_handicap(scenario, 0)
        spawn.write_text(scenario, encoding="latin-1")

        env = RA2Env(port=port, game_dir=str(inst),
                     frame_skip=max(1, args.frame_skip),
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        t_open = time.time()
        while not env.opening_done and time.time() - t_open < 420:
            env.step(0)
        if not env.opening_done:
            print("PROBE_OPENING_TIMEOUT wall=%.1fs" % (time.time() - t_open),
                  flush=True)
            return 5
        print("PROBE_OPENING done wall=%.1fs" % (time.time() - t_open),
              flush=True)

        M = env.M
        fs = env.fs
        items, kinds = catalog_from_state(M.state)
        names = {int(it.pointer_self): it.name for it in items}
        pmap = M.state.sc.prerequisite_map if M.state.sc.has_initials() else None
        base = NativeCommanderAdapter(fs, items=items, type_kinds=kinds,
                                      require_discovered=True, fair_view=True,
                                      prerequisite_map=pmap)
        executor = env.executor

        mask = base.observe()
        legal = np.asarray(mask["item_id"], dtype=np.int8)
        buildings = [it for it in items if int(it.kind) == int(QueueKind.BUILDING)]
        print("PROBE_CATALOG buildings=%d legal_buildings=%d"
              % (len(buildings),
                 sum(1 for it in buildings if legal[int(it.item_id)])),
              flush=True)
        for it in sorted(buildings, key=lambda it: it.cost)[:14]:
            print("PROBE_ITEM id=%s legal=%d cost=%s preq=%s triple=(%s,%s,%s) %s"
                  % (int(it.item_id), int(legal[int(it.item_id)]), it.cost,
                     tuple(int(p) for p in it.prerequisites),
                     hex(int(it.pointer_self)), int(it.array_index),
                     int(it.rtti), it.name),
                  flush=True)
        picked = [it for it in buildings if legal[int(it.item_id)]
                  and args.building.lower() in it.name.lower()]
        if not picked:
            print("PROBE_NO_LEGAL_BUILDING needle=%s" % args.building, flush=True)
            return 4
        item = min(picked, key=lambda it: it.cost)
        legacy = T.find_type(executor.sm, item.name)
        print("PROBE_PICK id=%d name=%s cost=%d triple=%s legacy=%s"
              % (int(item.item_id), item.name, int(item.cost),
                 item.command(),
                 "none" if legacy is None else
                 (hex(int(legacy.pointer_self)), int(legacy.array_index),
                  int(legacy.type))),
              flush=True)
        print("PROBE_PRE bld=%s" % sorted(
            names.get(int(base._objects[s, 1]), "?")
            for s in base.own_building_slots), flush=True)

        action = CommanderAction(mode=CommandMode.BUILD, group=GroupMode.ALL,
                                 item_id=int(item.item_id),
                                 queue=int(QueueKind.BUILDING))
        n_bld0 = len(base.own_building_slots)
        money0 = int(base._money)
        placed_seen = 0
        verdict_done = False
        # One cell is 256 coordinate units (pyra2yr builds its query grid with
        # ``* 256``, test_util.py:189), so the first ring probe - which offset
        # the yard by 6 and by 5 - never left the Construction Yard's own
        # footprint and got code 90 (= the "Proximity check failed"/"CanPlaceHere
        # check failed" throw in StateContext::place_building) on all 127 tries.
        # Push only cells the engine itself has approved.
        shm_spots = None
        shm_cursor = 0
        shm_hold = 0
        shm_codes = {}
        for step in range(args.steps):
            frame0 = int(base.snapshot.get("frame", 0) or 0)
            mask = base.observe()
            if step % args.press_every == 0:
                already = base._already_producing(item)
                res = base.translate(action, generation=base.generation)
                print("PROBE_PRESS step=%d in_queue_mask=%d already=%s res=%s "
                      "stats=%s" % (step, int(mask["item_id"][int(item.item_id)]),
                                    already,
                                    {k: res[k] for k in
                                     ("ok", "commands", "rejected", "reason",
                                      "seqs")},
                                    fs.command_stats()), flush=True)
            if step % 6 == 0 and not args.shm_place:
                try:
                    n = await asyncio.wait_for(executor.place_pending(M.state.s),
                                               timeout=8)
                    if n:
                        placed_seen += n
                        print("PROBE_PLACED step=%d n=%d" % (step, n), flush=True)
                except Exception as exc:  # noqa: BLE001
                    print("PROBE_PLACE_ERR step=%d %s: %s"
                          % (step, type(exc).__name__, str(exc)[:120]), flush=True)
            if args.shm_place and shm_hold > 0:
                shm_hold -= 1
            if args.shm_place and shm_hold == 0:
                # The question this answers is narrow but load-bearing: the ring
                # already proved the building really sits in limbo in the engine
                # (code 90, not 25), so if a place command on an *engine-approved*
                # cell still leaves bld=5, the dead link is the Place event
                # itself, and BUILD needs the MCV/Deploy route instead.
                from pyra2yr.util import array2coord
                obj = limbo_building(executor, int(base._own_house))
                limbo_src = "shm"
                if obj is None:
                    obj = grpc_limbo_building(M.state.s, int(base._own_house))
                    limbo_src = "grpc"
                cy = T.my_conyard(M.state.s, executor.sm)
                if obj is None or cy is None:
                    if step % 20 == 0:
                        print("PROBE_SHM step=%d skip limbo_obj=%s conyard=%s "
                              "fs_limbo=[%s]" % (step, obj is not None,
                                                 cy is not None,
                                                 " ".join(own_limbo_rows(base, names))),
                              flush=True)
                else:
                    yard = np.array([cy.coordinates.x, cy.coordinates.y, 0],
                                    dtype=float)
                    if shm_spots is None or shm_cursor >= len(shm_spots):
                        # ``get_place_locations`` only reads the object's type-class
                        # and house pointers (pyra2yr/test_util.py:193), so the
                        # gRPC object answers just as well as the shared-memory
                        # row -- and it must, because buildprobe8's fixed ring of
                        # cells around the yard got code=90 eight times in a row:
                        # the engine's own proximity check refuses synthetic
                        # offsets, which is a probe-geometry answer, not a game one.
                        try:
                            got = await asyncio.wait_for(
                                M.get_place_locations(yard, obj, 15, 15), timeout=8)
                            shm_spots = (None if got is None or len(got) == 0
                                         else np.asarray(got, dtype=np.int64))
                        except Exception as exc:  # noqa: BLE001
                            shm_spots = None
                            print("PROBE_SHM step=%d query_%s: %s"
                                  % (step, type(exc).__name__,
                                     str(exc)[:90]), flush=True)
                        shm_cursor = 0
                        print("PROBE_SHM step=%d spots=%d source=%s ptr=0x%x"
                              % (step, 0 if shm_spots is None else len(shm_spots),
                                 limbo_src, int(obj.pointer_self)), flush=True)
                    if shm_spots is not None and shm_spots.size:
                        s = shm_spots[shm_cursor % len(shm_spots)]
                        shm_cursor += 1
                        dist = int(float(np.sum((s.astype(float) - yard) ** 2)) ** 0.5)
                        if args.shm_place == 2:
                            try:
                                r = await asyncio.wait_for(
                                    M.M.place_building(
                                        building=obj,
                                        coordinates=array2coord(s)), timeout=6)
                                code = int(getattr(r, "result_code", -1))
                                err = str(getattr(r, "error_message", ""))[:70]
                                kind = "GRPCPLACE"
                            except Exception as exc:  # noqa: BLE001
                                code, err = -1, "%s: %s" % (
                                    type(exc).__name__, str(exc)[:70])
                                kind = "GRPCPLACE"
                        else:
                            seq = fs.enqueue_place_building(int(obj.pointer_self),
                                                            int(s[0]), int(s[1]),
                                                            int(s[2]))
                            res = {}
                            t0 = time.time()
                            while time.time() - t0 < 2.0:
                                res = fs.command_state(seq)
                                if res.get("state") in (2, 3):
                                    break
                                await asyncio.sleep(0.02)
                            code = int(res.get("code", -1))
                            err = "state=%s" % res.get("state")
                            kind = "SHMPLACE"
                        shm_codes[code] = shm_codes.get(code, 0) + 1
                        print("PROBE_%s step=%d ptr=0x%x cell=(%d,%d) dist=%d "
                              "spots=%d/%d code=%d err=%s codes=%s money=%d "
                              "bld=%d fs_limbo=[%s]"
                              % (kind, step, int(obj.pointer_self), int(s[0]),
                                 int(s[1]), dist, shm_cursor, len(shm_spots),
                                 code, err, shm_codes, base._money,
                                 len(base.own_building_slots),
                                 " ".join(own_limbo_rows(base, names))),
                              flush=True)
                        # Give the engine 25 steps to deliver the structure onto
                        # the map before the next cell is tried.
                        shm_hold = 25
            if step % 10 == 0:
                gs = M.state.s
                own = int(base._own_house)
                # Two instruments for the same question, side by side: the
                # shared-memory building list the whole training path counts
                # (`DAGGER_DEF bld=`) and the gRPC object list ``place_pending``
                # reads.  fix6 could only ever show ``placed=1`` on the second
                # one, which is how a dead state pump hid for eight batches.
                grpc_bld = sum(1 for o in gs.objects
                               if int(o.pointer_house) == own
                               and T.is_building(o) and o.on_map
                               and not o.in_limbo)
                print("PROBE_STATE step=%d frame=%d money=%d bld=%d grpc_bld=%d "
                      "fac=[%s] limbo=[%s] own_limbo=[%s] bad_replies=%s "
                      "restarts=%s attempts=%s out=%d do=%d ev=[%s]"
                      % (step, frame0, base._money, len(base.own_building_slots),
                         grpc_bld,
                         ";".join(factory_rows(base, names)),
                         " ".join(limbo_rows(base, names)),
                         " ".join(own_limbo_rows(base, names)),
                         getattr(M, "pump_bad_replies", 0),
                         getattr(M, "pump_restarts", 0),
                         {names.get(int(p), hex(int(p))): v for p, v
                          in getattr(executor, "_place_attempts", {}).items()},
                         len(gs.out_list), len(gs.do_list),
                         " ".join(event_rows(gs))),
                      flush=True)
            if placed_seen and not verdict_done:
                verdict_done = True
                print("PROBE_VERDICT step=%d fs_bld=%d placed=%d money0=%d "
                      "money=%d" % (step, len(base.own_building_slots),
                                    placed_seen, money0, base._money),
                      flush=True)
            if len(base.own_building_slots) > n_bld0:
                print("PROBE_VERDICT step=%d new_building_on_map=yes fs_bld=%d "
                      "placed=%d" % (step, len(base.own_building_slots),
                                     placed_seen), flush=True)
                break
            if step % 20 == 0:
                # ``PLACE_DBG rows=0`` while the shared-memory row says the yard
                # is at progress 54: one of the two representations is lying.  Ask
                # the gRPC state the same question ``place_pending`` asks it.
                gs = M.state.s
                rows = [(int(f.owner), int(f.object), int(f.progress_timer),
                         int(f.completed), int(f.on_hold))
                        for f in gs.factories if int(f.owner)]
                own = int(base._own_house)
                grpc_limbo = [(int(o.pointer_self),
                               names.get(int(o.pointer_technotypeclass),
                                         hex(int(o.pointer_technotypeclass))),
                               int(o.on_map), int(o.object_type))
                              for o in gs.objects
                              if o.in_limbo and int(o.pointer_house) == own]
                print("PROBE_GRPC step=%d frame=%d stage=%d n_obj=%d rows=%s "
                      "own_limbo=%s" % (step, int(gs.current_frame),
                                        int(gs.stage), len(gs.objects), rows,
                                        grpc_limbo), flush=True)
            if args.frame_skip > 0:
                target = frame0 + args.frame_skip
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    snap = fs.read()
                    if snap is not None and int(snap.get("frame", 0) or 0) >= target:
                        break
                    await asyncio.sleep(0.01)
            else:
                await asyncio.sleep(0.02)
        print("PROBE_END bld=%d placed=%d money=%d limbo=%s bld_names=%s"
              % (len(base.own_building_slots), placed_seen, base._money,
                 limbo_rows(base, names),
                 sorted(names.get(int(base._objects[s, 1]), "?")
                        for s in base.own_building_slots)), flush=True)
        return 0
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
