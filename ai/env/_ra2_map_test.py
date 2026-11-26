"""Offline validation of the original RA2/YR map reader."""
from __future__ import annotations

import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.ra2_map import (ISO_CELL_BYTES, OVERLAY_SIZE,  # noqa: E402
                         load_ra2_map)


def main() -> int:
    path = (AI / "game_ai1" / "Maps" / "Yuri's Revenge" /
            "2_across_the_frost.map")
    if not path.exists():
        raise FileNotFoundError(path)
    map_data = load_ra2_map(path)
    assert map_data.size == (0, 0, 90, 120), map_data.size
    assert map_data.local_size == (3, 7, 84, 105), map_data.local_size
    assert map_data.width == 90
    assert map_data.height == 240
    assert len(map_data.tiles) == (2 * 90 - 1) * 120
    assert len(map_data.tiles) * ISO_CELL_BYTES == 236280
    assert map_data.overlay.shape == (512, 512)
    assert map_data.overlay_data.shape == (512, 512)
    assert map_data.tile_ids.shape == (240, 90)
    assert map_data.overlay_values.shape == (240, 90)
    assert map_data.duplicate_cells == 0
    mapped = int((map_data.tile_ids >= 0).sum())
    overlays = int((map_data.overlay_ids != 0xFF).sum())
    assert mapped == 21175, mapped
    assert 0 < overlays < map_data.cell_count, overlays
    assert int(map_data.heights[map_data.tile_ids >= 0].min()) == 0
    assert int(map_data.heights.max()) > 0
    # The map must be cached by file identity rather than reparsed.
    assert load_ra2_map(path) is map_data
    print("RA2_MAP_OK", map_data.theater,
          "size", map_data.width, map_data.height,
          "records", len(map_data.tiles),
          "mapped", mapped,
          "overlays", overlays,
          "duplicates", map_data.duplicate_cells,
          "height_max", int(map_data.heights.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
