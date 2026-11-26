"""Offline ABI check for the fast-bridge shared-memory command ring."""
from __future__ import annotations

import mmap
import struct
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.faststate import (CMD_ENTRIES, CMD_MAGIC, CMD_OFFSET, CMD_OP_PLACE_BUILDING,
                           CMD_OP_PRODUCE, CMD_OP_TOTAL_DAMAGE_PROBE,
                           CMD_OP_UNIT_MISSION, CMD_OP_UNIT_ORDER, CMD_SLOT,
                           CMD_VERSION, MAP_CELL, MAP_MAX_W, MAP_OFFSET,
                           SIZE, FastState)


def main() -> int:
    tag = "ra2fast_59999"
    base = mmap.mmap(-1, SIZE, tagname=tag)
    try:
        struct.pack_into("<8I", base, CMD_OFFSET, CMD_MAGIC, CMD_VERSION,
                         0, 0, CMD_ENTRIES, 0, 0, 0)
        width, height, map_seq = 3, 4, 7
        struct.pack_into("<H", base, 2 * 4, 0)  # n_houses
        struct.pack_into("<I", base, 15 * 4,
                         width | (height << 10) | (map_seq << 20))
        for y in range(height):
            for x in range(width):
                off = MAP_OFFSET + (y * MAP_MAX_W + x) * MAP_CELL
                base[off:off + MAP_CELL] = bytes(
                    (x + 1, 1, 5, y, 2, 9, 0x34, 0x12,
                     0x4D, 0x01, 0, 0))
        fs = FastState(59999)
        assert fs.open(1)
        try:
            s1 = fs.enqueue_produce(0x11223344, 7, 9)
            s2 = fs.enqueue_unit_order(
                12, [0x101, 0x202], x=123, y=456, z=0)
            s3 = fs.enqueue_place_building(0x55667788, 10, 20, 0)
            s4 = fs.enqueue_total_damage_probe(0x99aabbcc, 15, 5, 2)
            s5 = fs.enqueue_unit_mission(
                10, [0x101], x=123, y=456, z=0)
            stats = fs.command_stats()
            assert (s1, s2, s3, s4, s5) == (1, 2, 3, 4, 5), (
                s1, s2, s3, s4, s5)
            assert stats["tail"] == 5 and stats["pending"] == 5, stats
            assert fs.command_state(s1)["op"] == CMD_OP_PRODUCE
            assert fs.command_state(s2)["op"] == CMD_OP_UNIT_ORDER
            assert fs.command_state(s3)["op"] == CMD_OP_PLACE_BUILDING
            assert fs.command_state(s4)["op"] == CMD_OP_TOTAL_DAMAGE_PROBE
            assert fs.command_state(s4)["arg0"] == 0x99aabbcc
            assert fs.command_state(s5)["op"] == CMD_OP_UNIT_MISSION
            grid = fs.read_map_grid()
            assert grid is not None
            assert (grid["width"], grid["height"], grid["map_seq"]) == (
                width, height, map_seq)
            assert grid["quick"].shape == (height, width)
            assert int(grid["passability"][3, 2]) == 3
            assert int(grid["overlay_type"][0, 0]) == 0x1234
            assert int(grid["tiberium_value"][0, 0]) == 0x14D
            print("FASTCMD_ABI_OK", SIZE, CMD_OFFSET, CMD_SLOT, stats,
                  "map", grid["passability"].shape)
        finally:
            fs.close()
    finally:
        base.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
