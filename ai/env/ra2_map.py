"""Offline reader for original RA2/YR ``.map`` / ``.yrm`` files.

The reader intentionally does not guess terrain passability from tile ids.
It exposes the exact decoded tile/overlay records so a later passability
layer can use either the native ``CellClass`` oracle or a tileset-aware
terrain database.

Format references:
  * https://modenc.renegadeprojects.com/IsoMapPack5
  * OpenRA ``ImportGen2MapCommand`` (LZO block framing)
  * OpenRA ``LZOCompression`` / ``LCWCompression``
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import struct
from typing import Mapping, Optional

import numpy as np


ISO_HEADER = 4
ISO_CELL_BYTES = 11
OVERLAY_SIDE = 512
OVERLAY_SIZE = OVERLAY_SIDE * OVERLAY_SIDE


class MapFormatError(ValueError):
    """Raised when a map container or compressed stream is malformed."""


def _trunc_div2(value: int) -> int:
    """C-style signed division by two (round toward zero)."""
    if value >= 0:
        return value // 2
    return -((-value) // 2)


def lzo1x_decompress_safe(src: bytes, expected_size: Optional[int] = None,
                          max_output: int = 256 * 1024 * 1024) -> bytes:
    """Decode one LZO1X byte stream with strict bounds checking.

    This is a Python translation of the public LZO1X decompression state
    machine (minilzo/LZO 2.x), not an approximation.  ``expected_size`` is
    the exact uncompressed size stored in the RA2 block header.
    """
    src = bytes(src)
    n = len(src)
    if n == 0:
        raise MapFormatError("empty LZO1X stream")
    if expected_size is not None:
        expected_size = int(expected_size)
        if expected_size < 0:
            raise MapFormatError("negative LZO output size")
        limit = min(int(max_output), expected_size)
    else:
        limit = int(max_output)

    out = bytearray()
    ip = 0

    def need_ip(count: int) -> None:
        if ip + count > n:
            raise MapFormatError(
                f"LZO input overrun at {ip}: need {count}, have {n - ip}")

    def copy_literals(count: int) -> None:
        nonlocal ip
        if count < 0:
            raise MapFormatError("negative LZO literal count")
        need_ip(count)
        if len(out) + count > limit:
            raise MapFormatError("LZO output overrun")
        out.extend(src[ip:ip + count])
        ip += count

    def copy_match(offset: int, count: int) -> None:
        if offset <= 0 or offset > len(out):
            raise MapFormatError(
                f"LZO invalid lookbehind {offset} at output {len(out)}")
        if count < 0 or len(out) + count > limit:
            raise MapFormatError("LZO output overrun")
        for _ in range(count):
            out.append(out[-offset])

    def extended(base: int, add: int) -> int:
        nonlocal ip
        while True:
            need_ip(1)
            value = src[ip]
            ip += 1
            if value != 0:
                return base + add + value
            base += 255
            if base > limit + 255:
                raise MapFormatError("LZO length overflow")

    need_ip(1)
    token = src[ip]
    if token > 17:
        ip += 1
        count = token - 17
        copy_literals(count)
        if count < 4:
            # The initial short literal run is followed directly by a match
            # token; consume it and enter match handling.
            need_ip(1)
            token = src[ip]
            ip += 1
            mode = "match"
        else:
            mode = "first_literal"
    else:
        # The first byte was only a look-ahead.  The outer loop must consume
        # it as the first literal-run token.
        mode = "outer"

    while True:
        if mode == "outer":
            need_ip(1)
            token = src[ip]
            ip += 1
            if token >= 16:
                mode = "match"
                continue
            if token == 0:
                token = extended(0, 15)
            copy_literals(token + 3)
            mode = "first_literal"
            continue

        if mode == "first_literal":
            need_ip(1)
            token = src[ip]
            ip += 1
            if token >= 16:
                mode = "match"
                continue
            need_ip(1)
            offset = (1 + 0x0800 + (token >> 2) +
                      (src[ip] << 2))
            ip += 1
            copy_match(offset, 3)
            mode = "match_done"
            continue

        if mode == "match":
            if token >= 64:
                need_ip(1)
                offset = 1 + ((token >> 2) & 7) + (src[ip] << 3)
                ip += 1
                copy_match(offset, (token >> 5) + 1)
            elif token >= 32:
                length = token & 31
                if length == 0:
                    length = extended(0, 31)
                need_ip(2)
                offset = (1 + (src[ip] >> 2) +
                          (src[ip + 1] << 6))
                ip += 2
                copy_match(offset, length + 2)
            elif token >= 16:
                offset = (token & 8) << 11
                length = token & 7
                if length == 0:
                    length = extended(0, 7)
                need_ip(2)
                offset += (src[ip] >> 2) + (src[ip + 1] << 6)
                ip += 2
                if offset == 0:
                    break
                copy_match(offset + 0x4000, length + 2)
            else:
                need_ip(1)
                offset = 1 + (token >> 2) + (src[ip] << 2)
                ip += 1
                copy_match(offset, 2)
            mode = "match_done"
            continue

        if mode == "match_done":
            trailing = src[ip - 2] & 3
            if trailing == 0:
                mode = "outer"
                continue
            copy_literals(trailing)
            need_ip(1)
            token = src[ip]
            ip += 1
            mode = "match"
            continue

        raise MapFormatError(f"invalid LZO state {mode}")

    if ip != n:
        raise MapFormatError(
            f"LZO trailing input: consumed {ip}, stream has {n}")
    if expected_size is not None and len(out) != expected_size:
        raise MapFormatError(
            f"LZO size mismatch: expected {expected_size}, got {len(out)}")
    return bytes(out)


def unpack_lzo_pack(data: bytes, expected_size: int) -> bytes:
    """Unpack RA2's little-endian (compressed, uncompressed) LZO blocks."""
    src = bytes(data)
    expected_size = int(expected_size)
    if expected_size < 0:
        raise MapFormatError("negative LZO pack size")
    out = bytearray()
    pos = 0
    blocks = 0
    while len(out) < expected_size:
        if pos + ISO_HEADER > len(src):
            raise MapFormatError(
                f"truncated LZO pack header at {pos}")
        compressed, uncompressed = struct.unpack_from("<HH", src, pos)
        pos += ISO_HEADER
        if compressed == 0 and uncompressed == 0:
            break
        end = pos + compressed
        if end > len(src):
            raise MapFormatError(
                f"LZO block {blocks} overruns input: {end} > {len(src)}")
        if len(out) + uncompressed > expected_size:
            raise MapFormatError(
                f"LZO block {blocks} overruns output: "
                f"{len(out) + uncompressed} > {expected_size}")
        block = lzo1x_decompress_safe(
            src[pos:end], expected_size=uncompressed)
        out.extend(block)
        pos = end
        blocks += 1
    if len(out) != expected_size:
        raise MapFormatError(
            f"LZO pack size mismatch: expected {expected_size}, "
            f"got {len(out)}")
    return bytes(out)


def lcw_decompress(src: bytes, expected_size: Optional[int] = None) -> bytes:
    """Decode a Westwood LCW/Format80 stream."""
    src = bytes(src)
    out = bytearray()
    pos = 0
    limit = int(expected_size) if expected_size is not None else (1 << 26)

    def need(count: int) -> None:
        if pos + count > len(src):
            raise MapFormatError(
                f"LCW input overrun at {pos}: need {count}")

    def append_count(count: int) -> None:
        if count < 0 or len(out) + count > limit:
            raise MapFormatError("LCW output overrun")

    while pos < len(src):
        cmd = src[pos]
        pos += 1
        if (cmd & 0x80) == 0:
            need(1)
            second = src[pos]
            pos += 1
            count = ((cmd & 0x70) >> 4) + 3
            lookback = ((cmd & 0x0F) << 8) + second
            if lookback <= 0 or lookback > len(out):
                raise MapFormatError(
                    f"LCW invalid lookbehind {lookback} at {len(out)}")
            append_count(count)
            for _ in range(count):
                out.append(out[-lookback])
        elif (cmd & 0x40) == 0:
            count = cmd & 0x3F
            if count == 0:
                break
            need(count)
            append_count(count)
            out.extend(src[pos:pos + count])
            pos += count
        else:
            count3 = cmd & 0x3F
            if count3 == 0x3E:
                need(3)
                count = struct.unpack_from("<H", src, pos)[0]
                pos += 2
                color = src[pos]
                pos += 1
                append_count(count)
                out.extend(bytes((color,)) * count)
            else:
                if count3 == 0x3F:
                    need(4)
                    count = struct.unpack_from("<H", src, pos)[0]
                    source = struct.unpack_from("<H", src, pos + 2)[0]
                    pos += 4
                else:
                    need(2)
                    count = count3 + 3
                    source = struct.unpack_from("<H", src, pos)[0]
                    pos += 2
                if source >= len(out):
                    raise MapFormatError(
                        f"LCW source {source} >= output {len(out)}")
                append_count(count)
                for _ in range(count):
                    out.append(out[source])
                    source += 1
        if len(out) >= limit:
            break

    if expected_size is not None and len(out) != expected_size:
        raise MapFormatError(
            f"LCW size mismatch: expected {expected_size}, got {len(out)}")
    return bytes(out)


def unpack_lcw_pack(data: bytes, expected_size: int) -> bytes:
    """Unpack RA2's little-endian (compressed, uncompressed) LCW blocks."""
    src = bytes(data)
    expected_size = int(expected_size)
    out = bytearray()
    pos = 0
    blocks = 0
    while len(out) < expected_size:
        if pos + ISO_HEADER > len(src):
            raise MapFormatError(f"truncated LCW pack header at {pos}")
        compressed, uncompressed = struct.unpack_from("<HH", src, pos)
        pos += ISO_HEADER
        if compressed == 0 and uncompressed == 0:
            break
        end = pos + compressed
        if end > len(src):
            raise MapFormatError(
                f"LCW block {blocks} overruns input: {end} > {len(src)}")
        if len(out) + uncompressed > expected_size:
            raise MapFormatError(
                f"LCW block {blocks} overruns output: "
                f"{len(out) + uncompressed} > {expected_size}")
        out.extend(lcw_decompress(src[pos:end],
                                  expected_size=uncompressed))
        pos = end
        blocks += 1
    if len(out) != expected_size:
        raise MapFormatError(
            f"LCW pack size mismatch: expected {expected_size}, "
            f"got {len(out)}")
    return bytes(out)


def parse_ini(text: str) -> dict[str, dict[str, str]]:
    """Small RA2 INI parser preserving section/key insertion order."""
    sections: dict[str, dict[str, str]] = {}
    current: Optional[dict[str, str]] = None
    last_key: Optional[str] = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(";") or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            current = sections.setdefault(name, {})
            last_key = None
            continue
        if current is None:
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            key = key.strip()
            current[key] = value.strip()
            last_key = key
        elif last_key is not None:
            current[last_key] += line
    return sections


def _decode_numbers(section: Mapping[str, str],
                    width: int = 2) -> bytes:
    def key_order(item):
        key = item[0]
        return (0, int(key)) if key.isdigit() else (1, key)

    text = "".join(value for _, value in sorted(section.items(),
                                                key=key_order))
    text = re.sub(r"\s+", "", text)
    if not text:
        return b""
    try:
        return base64.b64decode(text, validate=True)
    except Exception as exc:
        raise MapFormatError("invalid Base64 map section") from exc


ISO_DTYPE = np.dtype([
    ("rx", "<u2"),
    ("ry", "<u2"),
    ("tile", "<u2"),
    ("map_data", "<u2"),
    ("subtile", "u1"),
    ("height", "u1"),
    ("map_data2", "u1"),
])


@dataclass(frozen=True)
class Ra2Map:
    path: Path
    theater: str
    size: tuple[int, int, int, int]
    local_size: tuple[int, int, int, int]
    header_width: int
    header_height: int
    width: int
    height: int
    tiles: np.ndarray
    tile_ids: np.ndarray
    subtiles: np.ndarray
    heights: np.ndarray
    overlay: np.ndarray
    overlay_data: np.ndarray
    overlay_ids: np.ndarray
    overlay_values: np.ndarray
    duplicate_cells: int

    @property
    def cell_count(self) -> int:
        return self.width * self.height

    def overlay_index(self, x: int, y: int) -> int:
        """Return the 512x512 overlay index for an isometric map cell."""
        if not (0 <= x < self.width and 0 <= y < self.height):
            return -1
        rx = x + (y // 2) + 1
        ry = y - rx + self.width + 1
        if not (0 <= rx < OVERLAY_SIDE and 0 <= ry < OVERLAY_SIDE):
            return -1
        return rx + OVERLAY_SIDE * ry

    def tile_at(self, x: int, y: int) -> Optional[dict[str, int]]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            return None
        tile = int(self.tile_ids[y, x])
        if tile < 0:
            return None
        return {
            "tile": tile,
            "subtile": int(self.subtiles[y, x]),
            "height": int(self.heights[y, x]),
        }

    def summary(self) -> dict:
        present = self.tile_ids >= 0
        overlay_present = self.overlay_ids != 0xFF
        return {
            "path": str(self.path),
            "theater": self.theater,
            "size": self.size,
            "width": self.width,
            "height": self.height,
            "tile_records": int(len(self.tiles)),
            "mapped_cells": int(present.sum()),
            "duplicate_cells": int(self.duplicate_cells),
            "overlay_cells": int(overlay_present.sum()),
            "overlay_types": int(np.unique(
                self.overlay_ids[overlay_present]).size),
        }


def _tuple4(text: str) -> tuple[int, int, int, int]:
    values = [int(v.strip()) for v in text.split(",")]
    if len(values) != 4:
        raise MapFormatError(f"expected four integers, got {text!r}")
    return tuple(values)  # type: ignore[return-value]


def _build_cell_layers(tiles: np.ndarray, width: int, height: int):
    # ``tile`` is a uint16 in IsoMapPack5.  0xffff is the empty-tile
    # sentinel; keep the grid wide enough to represent the remaining IDs
    # without relying on NumPy's silent integer wrapping.
    tile_grid = np.full((height, width), -1, dtype=np.int32)
    sub_grid = np.full((height, width), -1, dtype=np.int32)
    height_grid = np.full((height, width), -1, dtype=np.int32)
    seen = np.zeros((height, width), dtype=bool)
    duplicates = 0
    for row in tiles:
        rx, ry = int(row["rx"]), int(row["ry"])
        dx = rx - ry + width - 1
        dy = rx + ry - width - 1
        x = _trunc_div2(dx)
        y = dy
        if not (0 <= x < width and 0 <= y < height):
            continue
        if seen[y, x]:
            duplicates += 1
        seen[y, x] = True
        tile = int(row["tile"])
        tile_grid[y, x] = -1 if tile == 0xFFFF else tile
        sub_grid[y, x] = int(row["subtile"])
        height_grid[y, x] = int(row["height"])
    return tile_grid, sub_grid, height_grid, duplicates


def _build_overlay_layers(overlay: np.ndarray, overlay_data: np.ndarray,
                          width: int, height: int):
    overlay_grid = np.full((height, width), 0xFF, dtype=np.uint8)
    overlay_data_grid = np.full((height, width), 0x00, dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            rx = x + (y // 2) + 1
            ry = y - rx + width + 1
            if not (0 <= rx < OVERLAY_SIDE and 0 <= ry < OVERLAY_SIDE):
                continue
            index = rx + OVERLAY_SIDE * ry
            overlay_grid[y, x] = overlay[index]
            overlay_data_grid[y, x] = overlay_data[index]
    return overlay_grid, overlay_data_grid


def _load_ra2_map(path: Path) -> Ra2Map:
    text = path.read_text(encoding="latin-1", errors="replace")
    ini = parse_ini(text)
    map_section = ini.get("Map")
    if map_section is None:
        raise MapFormatError("missing [Map] section")
    if "Size" not in map_section:
        raise MapFormatError("missing [Map] Size")
    size = _tuple4(map_section["Size"])
    left, top, right, bottom = size
    if right <= left or bottom <= top:
        raise MapFormatError(f"invalid [Map] Size: {size}")
    # RA2's isometric bounds and IsoMapPack5 count are expressed against the
    # absolute Right/Bottom values (normally Left/Top are zero).
    width = int(right)
    height = int(bottom * 2)
    local_text = map_section.get("LocalSize", map_section["Size"])
    local_size = _tuple4(local_text)
    theater = map_section.get("Theater", "").strip().upper()

    iso_section = ini.get("IsoMapPack5")
    if iso_section is None:
        raise MapFormatError("missing [IsoMapPack5] section")
    iso_compressed = _decode_numbers(iso_section)
    records = (2 * width - 1) * (height // 2)
    iso_raw = unpack_lzo_pack(iso_compressed, records * ISO_CELL_BYTES)
    tiles = np.frombuffer(
        iso_raw, dtype=ISO_DTYPE, count=records).copy()

    tile_grid, sub_grid, height_grid, duplicates = _build_cell_layers(
        tiles, width, height)

    overlay_section = ini.get("OverlayPack")
    overlay_data_section = ini.get("OverlayDataPack")
    if overlay_section:
        overlay = np.frombuffer(
            unpack_lcw_pack(_decode_numbers(overlay_section), OVERLAY_SIZE),
            dtype=np.uint8).copy()
    else:
        overlay = np.full((OVERLAY_SIZE,), 0xFF, dtype=np.uint8)
    if overlay_data_section:
        overlay_data = np.frombuffer(
            unpack_lcw_pack(_decode_numbers(overlay_data_section),
                            OVERLAY_SIZE),
            dtype=np.uint8).copy()
    else:
        overlay_data = np.zeros((OVERLAY_SIZE,), dtype=np.uint8)

    overlay_grid, overlay_data_grid = _build_overlay_layers(
        overlay, overlay_data, width, height)

    def header_int(key: str, default: int = 0) -> int:
        value = ini.get("Header", {}).get(key, "")
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    return Ra2Map(
        path=path,
        theater=theater,
        size=size,
        local_size=local_size,
        header_width=header_int("Width"),
        header_height=header_int("Height"),
        width=width,
        height=height,
        tiles=tiles,
        tile_ids=tile_grid,
        subtiles=sub_grid,
        heights=height_grid,
        overlay=overlay.reshape(OVERLAY_SIDE, OVERLAY_SIDE),
        overlay_data=overlay_data.reshape(OVERLAY_SIDE, OVERLAY_SIDE),
        overlay_ids=overlay_grid,
        overlay_values=overlay_data_grid,
        duplicate_cells=duplicates,
    )


@lru_cache(maxsize=32)
def _load_cached(path: str, mtime_ns: int, size: int) -> Ra2Map:
    # mtime_ns/size are cache-key inputs; their values are not otherwise used.
    del mtime_ns, size
    return _load_ra2_map(Path(path))


def load_ra2_map(path: str | Path) -> Ra2Map:
    """Load and cache an original RA2/YR map by path and file identity."""
    p = Path(path).resolve()
    stat = p.stat()
    return _load_cached(str(p), int(stat.st_mtime_ns), int(stat.st_size))


__all__ = [
    "ISO_CELL_BYTES",
    "MapFormatError",
    "OVERLAY_SIDE",
    "OVERLAY_SIZE",
    "Ra2Map",
    "lcw_decompress",
    "load_ra2_map",
    "lzo1x_decompress_safe",
    "parse_ini",
    "unpack_lcw_pack",
    "unpack_lzo_pack",
]
