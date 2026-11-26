"""Fast-bridge state snapshot + shared-memory command ring client.

Layout mirrors fastbridge_write() in ra2yrcpp/src/hooks_yr.cpp:
  header    64 B : seq, frame, n_houses, n_objects, n_factories, stage,
                   restart_seq, terminal_seq, terminal_kind, terminal_frame,
                   capabilities, restart_pending, request_seq, request_nonce,
                   request_ack, map_meta
  houses    64 B x 16   : self, money, power_out, power_drain, flags, pad,
                          faction[24], pad[12]
  objects   64 B x 4096 : self, type, house, x, y, health, flags,
                          dest_x, dest_y, array_index, mission,
                          burst_count, burst_index, reload_left, ammo,
                          current_weapon_slot
  object ext 32 B x 4096: StorageClass cargo[4], unit flags, pad[3]
  factories 32 B x 64   : owner, object, progress, flags, pad[4]
command ring            : 32 B header + 256 x 576 B slots
                          (produce / unit-order / place-building)
map grid                : 512 x 512 x 12 B cell descriptors
                          (passability, quick, land, height, level,
                           overlay_data, overlay_type u16, tiberium i32)
visibility grid          : 512 x 512 x 1 B explored/current-player mask
                          (written slowly; separate from map layout)
"""
from __future__ import annotations

import mmap
import hashlib
import struct

import numpy as np

HEADER = 64
REQUEST_SEQ = 48
REQUEST_NONCE = 52
REQUEST_ACK = 56
HOUSE = 64
OBJECT = 64
OBJECT_EXT = 32
FACTORY = 32
MAX_HOUSES = 16
MAX_OBJECTS = 4096
MAX_FACTORIES = 64
OBJECT_EXT_OFFSET = HEADER + MAX_HOUSES * HOUSE + MAX_OBJECTS * OBJECT
FACTORY_OFFSET = OBJECT_EXT_OFFSET + MAX_OBJECTS * OBJECT_EXT
CMD_OFFSET = FACTORY_OFFSET + MAX_FACTORIES * FACTORY
CMD_HEADER = 32
CMD_ENTRIES = 256
CMD_MAX_OBJECTS = 128
CMD_SLOT = 576
BASE_SIZE = CMD_OFFSET + CMD_HEADER + CMD_ENTRIES * CMD_SLOT
MAP_MAX_W = 512
MAP_MAX_H = 512
MAP_CELL = 12
MAP_OFFSET = BASE_SIZE
MAP_SIZE = MAP_MAX_W * MAP_MAX_H * MAP_CELL
VIS_SIZE = MAP_MAX_W * MAP_MAX_H
VIS_OFFSET = MAP_OFFSET + MAP_SIZE
SIZE = BASE_SIZE + MAP_SIZE + VIS_SIZE
MAP_META = 15 * 4

CMD_MAGIC = 0x32434D46       # "FMC2"
CMD_VERSION = 1
CMD_OP_PRODUCE = 1
CMD_OP_UNIT_ORDER = 2
CMD_OP_PLACE_BUILDING = 3
CMD_OP_TOTAL_DAMAGE_PROBE = 4
CMD_OP_WARHEAD_BY_NAME = 5
CMD_OP_POWER_PROBE = 6
CMD_OP_UNIT_MISSION = 7
CMD_OP_FIELD_PROBE = 8
CMD_STATE_EMPTY = 0
CMD_STATE_RUNNING = 1
CMD_STATE_OK = 2
CMD_STATE_ERROR = 3
CMD_FLAG_HAS_COORDINATES = 1
# REPAIR only: arg1 bit 1 asks for state 0 (wrench off) instead of state 1.
CMD_FLAG_WRENCH_OFF = 2

CAP_CARGO = 1 << 2
CAP_POWER_RATIO = 1 << 3
CAP_FACTORY_QUEUE = 1 << 4
CAP_MAP_TIBERIUM = 1 << 5
CAP_DISCOVERED = 1 << 6

HOUSE_FLAGS = {"defeated": 1, "current_player": 2, "winner": 4, "human": 8}
OBJECT_FLAGS = {
    "on_map": 1,
    "deployed": 2,
    "in_limbo": 4,
    "selected": 8,
    # Added by the fair-visibility fastbridge extension.  Older DLLs simply
    # leave this bit clear, which makes enemy targets fail closed.
    "discovered": 1 << 8,
    # A building, from the engine's own AbstractType.  ``deployed`` is a deploy
    # pose and foot soldiers have one, so it cannot be the building test.
    # Older DLLs leave this clear, which reproduces the pre-bit behaviour.
    "is_building": 1 << 9,
}
FACTORY_FLAGS = {"on_hold": 1, "completed": 2}


class FastState:
    """View of the shared-memory snapshot plus the command-ring producer."""

    def __init__(self, port: int):
        self.port = int(port)
        self._mm = None

    def open(self, timeout: float = 30.0) -> bool:
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                self._mm = mmap.mmap(-1, SIZE, tagname="ra2fast_%d" % self.port)
                return True
            except OSError:
                time.sleep(0.2)
        return False

    def close(self):
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None

    def frame(self):
        """Cheap header read: (seq, frame); (None, None) while mid-write."""
        mm = self._mm
        if mm is None:
            return None, None
        seq, frame = struct.unpack_from("<II", mm, 0)
        if seq & 1:
            return None, None
        return seq, frame

    def meta(self):
        """Read the fixed header, including terminal/restart generations.

        This is intentionally small: the defeat watcher can poll it without
        copying the 300 KB object table.  A stable seqlock value is required.
        """
        mm = self._mm
        if mm is None:
            return None
        for _ in range(10000):
            vals = struct.unpack_from("<16I", mm, 0)
            seq = vals[0]
            if seq & 1:
                continue
            seq2 = struct.unpack_from("<I", mm, 0)[0]
            if seq == seq2:
                return {
                    "seq": seq,
                    "frame": vals[1],
                    "n_houses": vals[2],
                    "n_objects": vals[3],
                    "n_factories": vals[4],
                    "stage": vals[5],
                    "restart_seq": vals[6],
                    "terminal_seq": vals[7],
                    "terminal_kind": vals[8],
                    "terminal_frame": vals[9],
                    "capabilities": vals[10],
                    "restart_pending": vals[11],
                    "request_seq": vals[12],
                    "request_nonce": vals[13],
                    "request_ack": vals[14],
                    "map_meta": vals[15],
                    "map_width": vals[15] & 0x3FF,
                    "map_height": (vals[15] >> 10) & 0x3FF,
                    "map_seq": (vals[15] >> 20) & 0x7FF,
                    "map_busy": bool(vals[15] & 0x80000000),
                }
        return None

    def request_restart(self, nonce: str) -> int:
        """Publish a restart request in the fast-state header.

        The DLL consumes the sequence on its next game-loop tick.  The
        request fields are separate from the snapshot seqlock so a request
        does not invalidate a state read.
        """
        mm = self._mm
        if mm is None:
            return 0
        nonce_u32 = int.from_bytes(
            hashlib.sha256(nonce.encode("ascii")).digest()[:4],
            "little",
            signed=False,
        )
        seq = (struct.unpack_from("<I", mm, REQUEST_SEQ)[0] + 1) & 0xffffffff
        struct.pack_into("<I", mm, REQUEST_NONCE, nonce_u32)
        struct.pack_into("<I", mm, REQUEST_ACK, 0)
        struct.pack_into("<I", mm, REQUEST_SEQ, seq)
        return seq

    # ---------------- shared-memory command ring ----------------------
    def command_stats(self) -> dict:
        """Return producer/consumer counters for the lock-free cmd ring."""
        mm = self._mm
        if mm is None:
            return {}
        vals = struct.unpack_from("<8I", mm, CMD_OFFSET)
        if vals[0] != CMD_MAGIC:
            return {}
        return {
            "magic": vals[0],
            "version": vals[1],
            "tail": vals[2],
            "head": vals[3],
            "capacity": vals[4],
            "dropped": vals[5],
            "executed": vals[6],
            "errors": vals[7],
            "pending": (vals[2] - vals[3]) & 0xffffffff,
        }

    def command_state(self, seq: int) -> dict:
        """Read one slot's state/code without waiting."""
        mm = self._mm
        if mm is None or not seq:
            return {}
        vals = struct.unpack_from("<8I", mm, CMD_OFFSET)
        cap = vals[4] or CMD_ENTRIES
        index = (int(seq) - 1) % cap
        off = CMD_OFFSET + CMD_HEADER + index * CMD_SLOT
        slot = struct.unpack_from("<4I", mm, off)
        return {
            "seq": slot[0],
            "op": slot[1],
            "state": slot[2],
            "code": slot[3],
            "action": struct.unpack_from("<I", mm, off + 20)[0],
            "arg0": struct.unpack_from("<I", mm, off + 24)[0],
            "arg1": struct.unpack_from("<I", mm, off + 28)[0],
            "rtti": struct.unpack_from("<I", mm, off + 32)[0],
            "x": struct.unpack_from("<I", mm, off + 36)[0],
            "y": struct.unpack_from("<I", mm, off + 40)[0],
            "z": struct.unpack_from("<I", mm, off + 44)[0],
            "reserved0": struct.unpack_from("<I", mm, off + 52)[0],
        }

    def _enqueue_command(self, op: int, *, action: int = 0,
                         arg0: int = 0, arg1: int = 0, rtti: int = 0,
                         x: int = 0, y: int = 0, z: int = 0,
                         building: int = 0, objects=()) -> int:
        """Publish one command; return its sequence or 0 if unavailable."""
        mm = self._mm
        if mm is None:
            return 0
        hdr = struct.unpack_from("<8I", mm, CMD_OFFSET)
        if hdr[0] != CMD_MAGIC:
            return 0
        tail, head = hdr[2], hdr[3]
        cap = hdr[4] or CMD_ENTRIES
        if ((tail - head) & 0xffffffff) >= cap:
            # Best-effort drop counter; the producer still falls back to WS.
            struct.pack_into("<I", mm, CMD_OFFSET + 20,
                             (hdr[5] + 1) & 0xffffffff)
            return 0
        ptrs = [int(p) & 0xffffffff for p in list(objects)[:CMD_MAX_OBJECTS]]
        seq = (tail + 1) & 0xffffffff
        off = CMD_OFFSET + CMD_HEADER + (tail % cap) * CMD_SLOT
        struct.pack_into(
            "<16I", mm, off,
            seq, op, CMD_STATE_EMPTY, 0, len(ptrs),
            action & 0xffffffff, arg0 & 0xffffffff, arg1 & 0xffffffff,
            rtti & 0xffffffff, x & 0xffffffff, y & 0xffffffff,
            z & 0xffffffff, building & 0xffffffff, 0, 0, 0,
        )
        if ptrs:
            struct.pack_into("<%dI" % len(ptrs), mm, off + 64, *ptrs)
        # Publish the slot only after all payload words are visible.
        struct.pack_into("<I", mm, CMD_OFFSET + 8, seq)
        return seq

    def enqueue_produce(self, type_ptr: int, array_index: int,
                        type_id: int) -> int:
        return self._enqueue_command(
            CMD_OP_PRODUCE,
            arg0=int(type_ptr),
            arg1=int(array_index),
            rtti=int(type_id),
        )

    def enqueue_unit_order(self, action: int, objects, x: int = 0,
                           y: int = 0, z: int = 0,
                           has_coordinates: bool = True,
                           target_object: int = 0,
                           wrench_off: bool = False) -> int:
        return self._enqueue_command(
            CMD_OP_UNIT_ORDER,
            action=int(action),
            arg0=int(target_object),
            arg1=((CMD_FLAG_HAS_COORDINATES if has_coordinates else 0)
                  | (CMD_FLAG_WRENCH_OFF if wrench_off else 0)),
            x=int(x), y=int(y), z=int(z),
            objects=(getattr(o, "pointer_self", o) for o in objects),
        )

    def enqueue_unit_mission(self, mission: int, objects, x: int = 0,
                             y: int = 0, z: int = 0,
                             has_coordinates: bool = True,
                             target_object: int = 0) -> int:
        """Queue an exact native ``Mission`` on selected objects.

        This is used for harvester missions (Harvest=10, Return=12), which
        are not representable in the older ``UnitAction`` enum.
        """
        return self._enqueue_command(
            CMD_OP_UNIT_MISSION,
            action=int(mission),
            arg0=int(target_object),
            arg1=CMD_FLAG_HAS_COORDINATES if has_coordinates else 0,
            x=int(x), y=int(y), z=int(z),
            objects=(getattr(o, "pointer_self", o) for o in objects),
        )

    def enqueue_field_probe(self, object_ptr: int, offset: int,
                            mode: int = 0) -> int:
        """Queue the read-only single-word object probe.

        ``mode``: 0 = u32 at ``offset``, 1 = u8 at ``offset``, 2 = WhatAmI,
        3 = current Mission, 4 = TechnoClass::IsDeployed().  The answer lands
        in the slot's ``reserved0`` (see ``command_state``).
        """
        return self._enqueue_command(
            CMD_OP_FIELD_PROBE,
            arg0=int(object_ptr),
            arg1=int(offset),
            rtti=int(mode),
        )

    def enqueue_place_building(self, building_ptr: int, x: int, y: int,
                               z: int = 0) -> int:
        return self._enqueue_command(
            CMD_OP_PLACE_BUILDING,
            building=int(building_ptr),
            x=int(x), y=int(y), z=int(z),
        )

    def enqueue_total_damage_probe(self, warhead_ptr: int, damage: int,
                                   armor: int, distance: int) -> int:
        """Queue the read-only native MapClass::GetTotalDamage oracle probe."""
        return self._enqueue_command(
            CMD_OP_TOTAL_DAMAGE_PROBE,
            action=int(distance),
            arg0=int(warhead_ptr),
            arg1=int(damage),
            rtti=int(armor),
        )

    def enqueue_warhead_by_name(self, name: str) -> int:
        """Resolve a native WarheadTypeClass pointer by its short INI ID."""
        raw = str(name).encode("ascii", "strict")[:4].ljust(4, b"\0")
        packed = int.from_bytes(raw, "little", signed=False)
        return self._enqueue_command(
            CMD_OP_WARHEAD_BY_NAME,
            arg0=packed,
        )

    def enqueue_power_probe(self) -> int:
        """Queue a read-only HouseClass power-state probe."""
        return self._enqueue_command(CMD_OP_POWER_PROBE)

    def read(self):
        """Full snapshot -> dict of numpy arrays (stable read or None)."""
        mm = self._mm
        if mm is None:
            return None
        for _ in range(10000):
            (seq, frame, nh, no, nf, stage, restart_seq, terminal_seq,
             terminal_kind, terminal_frame, capabilities, restart_pending,
             request_seq, request_nonce, request_ack, map_meta) = \
                struct.unpack_from("<16I", mm, 0)
            if seq & 1:
                continue
            houses = np.frombuffer(mm, dtype=np.uint32, count=nh * 16,
                                   offset=HEADER).reshape(-1, 16).copy()
            objs_off = HEADER + MAX_HOUSES * HOUSE
            objects = np.frombuffer(mm, dtype=np.uint32, count=no * 16,
                                    offset=objs_off).reshape(-1, 16).copy()
            ext = np.frombuffer(mm, dtype=np.uint32, count=no * 8,
                                offset=OBJECT_EXT_OFFSET).reshape(-1, 8).copy()
            fac_off = FACTORY_OFFSET
            factories = np.frombuffer(mm, dtype=np.uint32, count=nf * 8,
                                      offset=fac_off).reshape(-1, 8).copy()
            seq2 = struct.unpack_from("<I", mm, 0)[0]
            if seq == seq2:
                factions = []
                for i in range(nh):
                    base = HEADER + i * HOUSE + 24
                    raw = bytes(mm[base:base + 24])
                    factions.append(raw.split(b"\0", 1)[0].decode(
                        "ascii", "replace"))
                power_ratio = houses[:, 5].copy().view(np.float32)
                cargo_types = np.ascontiguousarray(
                    ext[:, :4]).view(np.float32)
                return {"seq": seq, "frame": frame, "stage": stage,
                        "restart_seq": restart_seq,
                        "terminal_seq": terminal_seq,
                        "terminal_kind": terminal_kind,
                        "terminal_frame": terminal_frame,
                        "capabilities": capabilities,
                        "restart_pending": restart_pending,
                        "request_seq": request_seq,
                        "request_nonce": request_nonce,
                        "request_ack": request_ack,
                        "map_meta": map_meta,
                        "map_width": map_meta & 0x3FF,
                        "map_height": (map_meta >> 10) & 0x3FF,
                        "map_seq": (map_meta >> 20) & 0x7FF,
                        "map_busy": bool(map_meta & 0x80000000),
                        "houses": houses, "objects": objects,
                        "factories": factories, "factions": factions,
                        "power_ratio": power_ratio,
                        "cargo_types": cargo_types,
                        "cargo": cargo_types.sum(axis=1),
                        "object_ext_flags": ext[:, 4].copy(),
                        "factory_queue": factories[:, 4:8].copy(),
                        "burst_count": objects[:, 11].copy(),
                        "burst_index": objects[:, 12].copy(),
                        "reload_left": objects[:, 13].copy(),
                        "ammo": objects[:, 14].copy(),
                        "weapon_slot": objects[:, 15].copy()}
        return None

    def read_map_grid(self):
        """Read the stable native cell table, or ``None`` if unavailable.

        The returned arrays are copies sized ``[map_height, map_width]``.
        ``quick`` is ``CellClass::QuickPassable`` from the running engine;
        ``passability`` is the raw ``PassabilityType`` enum.  Unknown cells
        have ``passability=255`` and ``quick=255``.  Use
        :func:`passable_mask` to turn these planes into a walkability mask --
        ``quick`` on its own is a ramp-entry test, not walkability.
        """
        mm = self._mm
        if mm is None:
            return None
        for _ in range(10000):
            vals = struct.unpack_from("<16I", mm, 0)
            seq = vals[0]
            meta = vals[15]
            width = meta & 0x3FF
            height = (meta >> 10) & 0x3FF
            map_seq = (meta >> 20) & 0x7FF
            if (seq & 1) or (meta & 0x80000000):
                continue
            if width == 0 or height == 0:
                continue
            if width > MAP_MAX_W or height > MAP_MAX_H:
                return None
            raw = mm[MAP_OFFSET:MAP_OFFSET + MAP_MAX_W * MAP_MAX_H *
                     MAP_CELL]
            seq2 = struct.unpack_from("<I", mm, 0)[0]
            if seq != seq2:
                continue
            table = np.frombuffer(
                raw, dtype=np.uint8, count=MAP_MAX_W * MAP_MAX_H * MAP_CELL
            ).reshape(MAP_MAX_H, MAP_MAX_W, MAP_CELL)[:height, :width]
            vis_raw = mm[VIS_OFFSET:VIS_OFFSET + VIS_SIZE]
            known = np.frombuffer(
                vis_raw, dtype=np.uint8, count=VIS_SIZE
            ).reshape(MAP_MAX_H, MAP_MAX_W)[:height, :width].copy()
            return {
                "seq": seq,
                "map_seq": map_seq,
                "width": width,
                "height": height,
                "passability": table[:, :, 0].copy(),
                "quick": table[:, :, 1].copy(),
                "land_type": table[:, :, 2].copy(),
                "cell_height": table[:, :, 3].copy(),
                "level": table[:, :, 4].copy(),
                "overlay_data": table[:, :, 5].copy(),
                "overlay_type": (
                    table[:, :, 6].astype(np.uint16) |
                    (table[:, :, 7].astype(np.uint16) << 8)),
                "tiberium_value": (
                    table[:, :, 8].astype(np.int32) |
                    (table[:, :, 9].astype(np.int32) << 8) |
                    (table[:, :, 10].astype(np.int32) << 16) |
                    (table[:, :, 11].astype(np.int32) << 24)),
                "known": known > 0,
            }
        return None


# ``PassabilityType`` values that never admit a ground order: 2 = Destroyable
# (tree / wall), 3 = Beach, 4 = Water, 6 = Impassable, 7 = OutsideMap.
PASSABILITY_BLOCKED = (2, 3, 4, 6, 7)


def passable_mask(grid) -> np.ndarray:
    """Walkability per cell, from the raw ``PassabilityType`` byte.

    Only ``Passable(0)``, ``Crushable(1)`` and ``HasFreeSpots(5)`` admit a
    ground order; ``0xFF`` means the cell table never wrote a value.  ``quick``
    takes no part in this -- ``CellClass::QuickPassable`` (0x487950) is
    ``Cell::IsPassable`` evaluated at the cell centre with the isometric ramp
    value, i.e. a ramp-entry test, and on the calibration map it read 0 for 375
    cells a GI walked into while reading 1 for *every* Water and OutsideMap cell.

    Calibration = 44 single-GI MOVE probes across two maps
    (``ai/runs/passable_class{1,2,3}.out.log`` on env127's 238x238 arctic_circle,
    ``passable_class_dryheat{,2}.out.log`` on the 122x122 dry_heat, 2026-10-21).
    Each probe waits for the soldier to stand still (``Mission == Guard``) before
    ordering, which is what makes them usable: the earlier 20-probe census
    (``deploy_ctx4_reach``) had no idle gate, so a "Move" reading there can be
    the *previous* order still running -- that is where its two apparent
    Beach/Water acceptances came from.  Accepted: (passability, quick) = (0,0)
    x5, (0,1) x7, (5,0) x2.  Refused: (2,1) x7, (3,0) x2, (3,1) x6, (4,1) x6,
    (6,1) x3, (7,1) x6 -- no class ever split.  18 of the 44 were ordered from
    ``d0 == 1``, the soldier already standing next to the cell, so those refuse
    the cell itself rather than a path to it; that subset is where class 6
    Impassable lands, since arctic_circle contains none of it and the p=6 rule
    was previously unmeasured.  ``quick == 1`` agreed with the engine on 9/44,
    this rule on 44/44.
    """
    passability = grid.get("passability")
    if passability is None:
        return np.ones((int(grid["height"]), int(grid["width"])), dtype=bool)
    passability = np.asarray(passability, dtype=np.uint8)
    if not passability.size:
        return np.ones((int(grid["height"]), int(grid["width"])), dtype=bool)
    return (passability != 0xFF) & ~np.isin(passability, PASSABILITY_BLOCKED)
