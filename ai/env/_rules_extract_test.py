"""Validate original MIX -> rulesmd.ini -> Tensor Core rule table."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.extract_rules import (ARMOR_INDEX, ARMOR_ORDER, EXPAND,  # noqa: E402
                               OUT_JSON, XCC, parse_ini, parse_verses,
                               spec_from_section)
from env.mix_reader import MixFile, load_xcc_names  # noqa: E402


def main() -> int:
    names = load_xcc_names(XCC)
    mix = MixFile(EXPAND, names)
    raw = mix.extract_name("rulesmd.ini")
    assert len(raw) > 500_000
    text = raw.decode("utf-8", errors="replace")
    sections = parse_ini(text)
    assert "E1" in sections and "MTNK" in sections and "GAPOWR" in sections
    assert spec_from_section(sections, "E1", "infantry", False)
    assert spec_from_section(sections, "MTNK", "tank", False)
    e1 = spec_from_section(sections, "E1", "infantry", False)
    mtnk = spec_from_section(sections, "MTNK", "tank", False)
    assert e1["armor_id"] == ARMOR_INDEX["none"]
    assert mtnk["armor_id"] == ARMOR_INDEX["heavy"]
    assert e1["warhead"] == "SA" and mtnk["warhead"] == "AP"
    assert e1["verses"][ARMOR_INDEX["heavy"]] == 0.25
    assert mtnk["verses"][ARMOR_INDEX["none"]] == 0.25
    assert e1["prone_damage"] == 0.7
    # [E1] Secondary=Para is the deployed gun (Report GIAttackDeployed):
    # 25 damage / range 5 against M60's 15 / 4, so the deploy posture is a real
    # stat change and not a cosmetic animation.
    assert e1["aa"] is False and e1["aa_any"] is False
    assert e1["secondary_weapon"] == "Para"
    assert e1["secondary_damage"] == 25.0
    assert e1["secondary_range"] == 5.0
    assert e1["deployer"] is True and e1["deploy_fire"] is True
    ggi = spec_from_section(sections, "GGI", "infantry", False)
    assert ggi["aa"] is False and ggi["aa_any"] is True
    assert ggi["secondary_weapon"] == "MissileLauncher"
    assert ggi["secondary_damage"] == 40.0 and ggi["secondary_range"] == 8.0
    assert ggi["secondary_aa"] is True
    ifv = spec_from_section(sections, "FV", "vehicle", False)
    assert ifv["weapon_count"] == 17 and ifv["conditional_weapons"] is True
    pill = spec_from_section(sections, "GAPILL", "building", True)
    assert pill["can_be_occupied"] is False and pill["max_occupants"] == 0
    bunker = spec_from_section(sections, "NABNKR", "building", True)
    assert bunker["can_be_occupied"] is True and bunker["max_occupants"] == 5
    assert mtnk["prone_damage"] == 0.5
    assert mtnk["cell_spread"] == 0.3
    assert mtnk["percent_at_max"] == 0.5
    assert parse_verses("100%,80%,80%,50%,25%,25%,75%,50%,25%,100%,100%")[5] == 0.25
    assert len(ARMOR_ORDER) == 11
    specs = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert [s["name"] for s in specs[:3]] == ["infantry", "tank", "building"]
    assert len(specs) >= 7
    full_path = OUT_JSON.with_name(OUT_JSON.stem + ".full" + OUT_JSON.suffix)
    if full_path.exists():
        full = json.loads(full_path.read_text(encoding="utf-8"))
        assert len(full) > len(specs)
    manifest_path = OUT_JSON.with_name(
        OUT_JSON.stem + ".manifest" + OUT_JSON.suffix)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["armor_order"] == list(ARMOR_ORDER)
        assert "M60" in manifest["weapons"]
        assert "SA" in manifest["warheads"]
        assert manifest["warheads"]["SA"]["verses"][5] == 0.25
    print("RULES_EXTRACT_OK", len(raw), len(sections),
          hashlib.sha256(raw).hexdigest()[:16], len(specs),
          "full", len(full) if full_path.exists() else 0,
          "armor", len(ARMOR_ORDER))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
