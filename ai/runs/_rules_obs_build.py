"""Build the item_id -> rule-feature matrix the commander observation will carry.

Task #88: cost/range/damage/armour currently reach the policy only through the
mask and the labels, so the learner cannot express "my gun outranges his tower".
The features come from env/tensor_rules.full.json; the id->name link comes from
either a live catalog dump (_catalog_dump.py) or the names recoverable offline
from the corpus `reason` column (dagger:<why>:<Item Name>).

Run:
  python runs/_rules_obs_build.py --idname runs/_idname_recovered.json \
      --out runs/type_features.npz

Fix round R1 (2026-10-23): every column is normalised into [0,1] HERE, with one
documented reference constant per column, matching the encoder convention
(`commander_observation.py` writes every entity feature as min(x/scale, 1)).
The raw card broke that: over the 549 known rows `damage` reached 41.67 and
`power` spanned -1..10, so 29 unbounded columns dominated the 10 normalised
entity columns concatenated beside them.  Round 26 (2026-10-24) grew the card
29 -> 45 with the second weapon slot, the anti-* weights, guard range and the
occupancy/defense flags.  The mapping written to the npz
(`scales`, `offsets`, `norm`) is:

    column = clip(offset + raw / scale, 0.0, 1.0)
    positive   : offset 0.0, scale = documented max  (cost 5000, damage 5000 …)
    centred    : offset 0.5, scale = 2 * documented max |value|
                 (signed quantities; 0 lands on 0.5, the -1 unknown/not-applicable
                 sentinel stays inside [0,1] without colliding with a real value;
                 power follows the controller formula clip(0.5 + x/20) on the
                 old /200 column, i.e. raw / 4000)
    verses (11): offset 0.0, one shared scale 4.0 — the observed max multiplier
                 lands at exactly 1.0.

Reference constants were chosen from the measured per-column extremes of the
pre-fix card (kept at runs/_fix2_type_features_prev.npz); unknown ids stay
exactly-zero rows because normalisation only runs on rows being written.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

AI = pathlib.Path(__file__).resolve().parents[1]

# (column name, norm mode, reference) — see the module docstring for the formula.
SCALARS = [
    ("cost", "pos", 5000.0),            # measured max cost (5000)
    ("range", "centred", 50.0),         # max 25; -1 sentinel -> 0.48 != 0 -> 0.50
    ("minimum_range", "centred", 16.0), # max 8;  -1 sentinel -> 0.4375
    ("damage", "pos", 5000.0),          # measured max damage (was 41.67 * 120)
    ("cooldown", "pos", 20.0),          # measured max
    ("burst", "pos", 2.0),              # measured max (min 1 -> 0.5)
    ("speed", "pos", 1.0),              # measured max 0.78125
    ("sight", "pos", 12.0),             # measured max 12
    ("max_hp", "pos", 6000.0),          # measured max 6000 (was 5.0 * 1200)
    ("build_time", "pos", 50.0),        # measured max 50
    ("tech_level", "centred", 30.0),    # max 15; -1 sentinel -> 0.4667
    ("armor_id", "centred", 20.0),      # max 10; -1 sentinel -> 0.45
    ("power", "centred", 4000.0),       # generator 2000 -> 1.0, consumer -200 -> 0.45
    ("storage", "pos", 200.0),          # measured max 200
    ("is_building", "pos", 1.0),        # 0/1 flags stay 0/1
    ("harvester", "pos", 1.0),
    ("refinery", "pos", 1.0),
    ("powered", "pos", 1.0),
    # 29 -> 45 (2026-10-24): the card carried only the primary weapon, so a
    # Guardian GI's AA missile and a Flak Track's flak gun were invisible, and
    # it could not say whether a type is a base defense, a multi-weapon
    # conditional (IFV: 17), or garrisonable.  All new columns come straight
    # out of the extractor's rulesmd read.
    ("aa", "pos", 1.0),                 # primary projectile air flag
    ("ag_any", "pos", 1.0),             # any slot hits ground
    ("aa_any", "pos", 1.0),             # any slot hits air
    ("secondary_aa", "pos", 1.0),
    ("secondary_ag", "pos", 1.0),
    ("guard_range", "centred", 60.0),   # measured max 30; -1 -> 0.483
    ("anti_infantry", "pos", 25.0),     # measured max 25
    ("anti_armor", "pos", 25.0),
    ("anti_air", "pos", 25.0),
    ("max_occupants", "pos", 10.0),     # measured max 10 (battle bunker 5)
    ("secondary_damage", "pos", 10000.0),  # measured max 10000
    ("secondary_range", "centred", 40.0),  # measured max 20
    ("is_base_defense", "pos", 1.0),
    ("conditional_weapons", "pos", 1.0),   # weapon slots swapped by context
    ("weapon_count", "pos", 17.0),         # measured max 17 (IFV)
    ("can_be_occupied", "pos", 1.0),
]
VERSES_DIM = 11
VERSE_REF = 4.0                         # measured max effectiveness multiplier
ITEM_DIM = len(SCALARS) + VERSES_DIM
NORM = [m for _, m, _ in SCALARS] + ["pos"] * VERSES_DIM
REFS = [r for _, _, r in SCALARS] + [VERSE_REF] * VERSES_DIM
OFFSETS = [0.5 if m == "centred" else 0.0 for m in NORM]


def _normalise(raw: float, mode: str, ref: float) -> float:
    x = raw / ref if mode == "pos" else 0.5 + raw / ref
    return float(min(max(x, 0.0), 1.0))


def _num(rec, key, mode, ref):
    v = rec.get(key)
    if isinstance(v, bool):
        return _normalise(float(v), mode, ref)
    if isinstance(v, (list, dict, str)) or v is None:
        # absent/not-a-number: 0 raw.  For positive columns that is 0.0, for
        # centred columns the neutral 0.5; the row is still only ever written
        # for ids the builder RESOLVED (known=True), so unknown rows stay 0.
        return _normalise(0.0, mode, ref)
    try:
        return _normalise(float(v), mode, ref)
    except (TypeError, ValueError):
        return _normalise(0.0, mode, ref)


def verses_vector(rec):
    verses = rec.get("verses")
    out = [0.0] * VERSES_DIM
    if isinstance(verses, list):
        for i, v in enumerate(verses[:VERSES_DIM]):
            try:
                out[i] = _normalise(float(v), "pos", VERSE_REF)
            except (TypeError, ValueError):
                pass
    return out


def build(records, idname):
    feats = np.zeros((1024, ITEM_DIM), dtype=np.float32)
    known = np.zeros(1024, dtype=bool)
    by_disp, by_sec = {}, {}
    for r in records:
        by_disp.setdefault(str(r.get("display_name", "")).strip().lower(), r)
        by_sec.setdefault(str(r.get("section", "")).strip().lower(), r)
        by_sec.setdefault(str(r.get("name", "")).strip().lower(), r)
    resolved, missed = 0, []
    for iid, nm in idname.items():
        i = int(iid)
        if not 0 <= i < 1024:
            continue
        key = str(nm).strip().lower()
        rec = by_disp.get(key) or by_sec.get(key)
        if rec is None:
            missed.append(nm)
            continue
        row = [_num(rec, k, m, r) for k, m, r in SCALARS] + verses_vector(rec)
        feats[i] = np.asarray(row[:ITEM_DIM], dtype=np.float32)
        known[i] = True
        resolved += 1
    return feats, known, resolved, missed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default=str(AI / "env" / "tensor_rules.full.json"))
    ap.add_argument("--idname", action="append", default=[],
                    help="JSON {item_id: name}; repeatable, later files win")
    ap.add_argument("--corpus", default=str(AI / "runs" / "commander_bc3c.npz"))
    ap.add_argument("--out", default=str(AI / "runs" / "type_features.npz"))
    args = ap.parse_args()

    records = json.loads(pathlib.Path(args.rules).read_text(encoding="utf-8"))
    idname = {}
    for path in args.idname:
        idname.update(json.loads(pathlib.Path(path).read_text(encoding="utf-8")))
    if not idname:
        print("RULES_OBS_FAIL idname=0 (pass --idname runs/_idname_recovered.json)")
        return 2
    feats, known, resolved, missed = build(records, idname)
    names = np.array([str(idname.get(str(i), "")) for i in range(1024)],
                     dtype="<U48")
    cols = [k for k, _, _ in SCALARS] + ["verse_%d" % i for i in range(VERSES_DIM)]
    np.savez_compressed(args.out, feats=feats, known=known, names=names,
                        item_dim=np.array(ITEM_DIM, dtype=np.int64),
                        scalars=np.array(cols, dtype="<U24"),
                        norm=np.array(NORM, dtype="<U8"),
                        scales=np.array(REFS, dtype=np.float64),
                        offsets=np.array(OFFSETS, dtype=np.float64))
    print("RULES_OBS norm columns (column = clip(offset + raw/scale, 0, 1)):")
    for c, m, s in zip(cols, NORM, REFS):
        print("RULES_OBS   %-14s mode=%-8s scale=%.1f offset=%.1f"
              % (c, m, s, 0.5 if m == "centred" else 0.0))
    kn = feats[known]
    bad = np.nonzero((kn.min(axis=0) < 0.0) | (kn.max(axis=0) > 1.0))[0]
    print("RULES_OBS known_rows=%d range_check=%s"
          % (int(known.sum()),
             "ok[0,1]" if bad.size == 0 else "FAIL cols %s" % bad.tolist()))
    for i, c in enumerate(cols):
        clip_hi = int((feats[known][:, i] >= 1.0).sum())
        print("RULES_OBS   %-14s min=%.3f max=%.3f mean=%.3f clipped_at_1=%d"
              % (c, kn[:, i].min(), kn[:, i].max(), kn[:, i].mean(), clip_hi))

    z = np.load(args.corpus, allow_pickle=False)
    legal = np.nonzero((z["mask_item_id"] > 0).any(axis=0))[0]
    ent = np.unique(np.rint(z["entities"][..., 5] * 1024).astype(np.int64)
                    [z["entity_mask"]])
    lab = z["label_item_id"]
    lab = np.unique(lab[lab >= 0])
    vis = int(z["entity_mask"].astype(bool).sum())
    hit_rows = int(np.asarray([known[i] for i in
                               np.rint(z["entities"][..., 5] * 1024
                                       ).astype(np.int64)[z["entity_mask"]]]
                              ).sum())
    print("RULES_OBS ids_named=%d resolved=%d unresolved_names=%s"
          % (len(idname), resolved, missed or "none"))
    print("RULES_OBS corpus=%s legal_ids=%d covered=%d entity_ids=%d covered=%d "
          "label_ids=%d covered=%d"
          % (pathlib.Path(args.corpus).name, len(legal),
             int(known[legal].sum()), len(ent), int(known[ent].sum()),
             len(lab), int(known[lab].sum())))
    print("RULES_OBS visible_entity_rows=%d rows_with_features=%d coverage=%.3f "
          "item_dim=%d" % (vis, hit_rows, hit_rows / max(1, vis), ITEM_DIM))
    print("RULES_OUT %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
