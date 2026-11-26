"""The rule card must reach the policy, and the card-less path must not move.

Four assertion groups, all CPU, all random weights, nothing trained:

1. ``_type_index`` de-quantises the entity type column losslessly -- the card is
   indexed from data that is already in the corpus, so no new tensor and no new
   call-site argument is needed.
2. the card is inside the computation graph, ADDITIVE to the flat head (fix
   round R1 ruling: the card must ADD structure, not REPLACE the head).
   The two probes are deliberately separated: (a) same entities, different
   card values -> the item logits move; (b) same card, different entity item
   id -> the item logits move.  (b) alone would pass with no card at all,
   because the type column is also an entity-encoder input; only (a) proves
   the *card* path.  On top of that the flat `heads.item_id` must still exist
   next to a carded model, `item_ctx` must start at exactly zero, and the
   carded item logits at init must equal `heads.item_id(h)` to 1e-6 -- the
   statement that the card term contributes nothing before training and a
   warm start from a card-less checkpoint is undisturbed.
3. card-less isomorphism (controller ruling, replaces the plan's "20 keys"
   count, which was circular -- a hardcoded number can pass while the
   architecture is broken).  Shapes are asserted against the contract constants,
   and a card-less state dict is re-loaded strictly with an empty
   fresh/unexpected report: a stray new parameter would show up as ``fresh``.
4. checkpoint round-trip through the production reconstruction helper, plus
   the card-data invariants the fix round added: every column of a known row
   lies inside [0,1] (the observation convention the entity encoder is built
   on), and an unresolvable id stays an exactly-zero row.  A legacy
   ``rule_card_known`` key in the checkpoint must be IGNORED: the model keeps
   no such buffer (the all-zero-unknown invariant is enforced where the data
   is read, in ``load_rule_card``, not as dead model state).
5. the 29 -> 45 growth carries the SECOND weapon slot: Guardian GI's primary
   M60 has ``aa=0`` while its MissileLauncher is ``secondary_aa=1``; the Pill
   Box is a base defense that cannot be garrisoned; the Battle Bunker can; the
   IFV is the 17-slot conditional case.  A primary-only card would fail every
   one of these and the teacher's AA picker would keep a name whitelist.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import ACTION_HEADS  # noqa: E402
from env.commander_observation import ENTITY_DIM  # noqa: E402
from env.commander_policy_v2 import (  # noqa: E402
    RULE_CARD_DIM,
    CommanderPolicyV2,
    _type_index,
    build_policy,
    load_model_state,
    load_rule_card,
    masked_logits_v2,
)

CARD_PATH = str(AI / "runs" / "type_features.npz")
N_ENT = 32
COST_SCALE = 2000.0            # runs/_rules_obs_build.py SCALARS[0]
COST_COL = 0
ITEM_A, ITEM_B = 5, 9          # arbitrary catalog ids for the probe


def _entities(type_col: np.ndarray) -> torch.Tensor:
    """[N, ENTITY_DIM] with the type column set and everything else fixed."""
    ent = np.zeros((len(type_col), ENTITY_DIM), dtype=np.float32)
    ent[:, 0] = 1.0                       # alive
    ent[:, 1] = 1.0                       # own house
    ent[:, 5] = type_col
    ent[:, 6] = 0.2                       # kind
    return torch.from_numpy(ent).unsqueeze(0)


def _batch(b: int = 1, n: int = N_ENT) -> tuple:
    torch.manual_seed(0)
    type_col = (np.arange(n) % 40).astype(np.float32) / 1024.0
    return (_entities(type_col),
            torch.ones(b, n, dtype=torch.bool),
            torch.randn(b, 4, 64, 64),
            torch.randn(b, 16))


def _synth_card() -> torch.Tensor:
    """A card with only the cost column filled for ITEM_A / ITEM_B."""
    card = torch.zeros((ACTION_HEADS["item_id"], RULE_CARD_DIM))
    card[ITEM_A, COST_COL] = 200.0 / COST_SCALE
    card[ITEM_B, COST_COL] = 800.0 / COST_SCALE
    return card


def _forward(model: CommanderPolicyV2, ent: torch.Tensor, mask, grid, glob):
    with torch.no_grad():
        logits, _ = model(grid, ent, mask, glob)
    return logits


def group1_type_index() -> list[str]:
    bad = []
    for k in (0, 7, 550, 1023):
        # exactly how CommanderObservationEncoder writes the column
        col = np.minimum(float(k) / 1024.0, 1.0).astype(np.float32)
        got = int(_type_index(_entities(np.full(N_ENT, col,
                                                dtype=np.float32)))[0, 0])
        if got != k:
            bad.append("roundtrip k=%d got=%d" % (k, got))
    if float(np.rint((550.0 / 1024.0) * 1024.0)) != 550.0:
        bad.append("float-rint 550")
    # padding rows (all-zero entity) must index row 0 and never go out of range
    idx = _type_index(torch.zeros(1, 4, ENTITY_DIM))
    if idx.min().item() != 0 or idx.max().item() != 0:
        bad.append("zero-rows idx=%s" % idx.unique().tolist())
    idx = _type_index(_entities(np.full(N_ENT, 1.0, dtype=np.float32)))
    if int(idx.max()) != ACTION_HEADS["item_id"] - 1:
        bad.append("saturated idx=%d" % int(idx.max()))
    return bad


def group2_card_in_graph() -> list[str]:
    bad = []
    ent, mask, grid, glob = _batch()
    card = _synth_card()
    torch.manual_seed(1)
    with_cost = CommanderPolicyV2(global_dim=16, rule_card=card)
    torch.manual_seed(1)
    zero_card_model = CommanderPolicyV2(
        global_dim=16, rule_card=torch.zeros_like(card))
    # (a) same entities, different card values: only the card path can do this
    # (with a zero `item_ctx` it reaches the logits through the entity encoder;
    # after training the bilinear term carries it too)
    a = _forward(with_cost, ent, mask, grid, glob)["item_id"]
    b = _forward(zero_card_model, ent, mask, grid, glob)["item_id"]
    if float((a - b).abs().max()) <= 1e-6:
        bad.append("card-not-in-graph maxdiff=%.3e"
                   % float((a - b).abs().max()))
    # (b) same card, entity item id swapped from the 200-cost row to the
    # 800-cost row -- the plan's probe
    ent_b = ent.clone()
    ent_b[0, 3, 5] = ITEM_B / 1024.0
    c = _forward(with_cost, ent_b, mask, grid, glob)["item_id"]
    if float((a - c).abs().max()) <= 1e-6:
        bad.append("cost-swap-no-effect maxdiff=%.3e"
                   % float((a - c).abs().max()))
    # ... and the decomposition still hands `masked_logits_v2` and `choose()`
    # exactly the width they already index their 1024-column mask against.
    if tuple(a.shape) != (1, ACTION_HEADS["item_id"]):
        bad.append("item-logit-width %s" % (tuple(a.shape),))
    m = torch.zeros(1, ACTION_HEADS["item_id"], dtype=torch.bool)
    m[0, ITEM_A] = True
    m[0, ITEM_B] = True
    masked = masked_logits_v2({"item_id": a}, {"item_id": m})["item_id"]
    if tuple(masked.shape) != (1, ACTION_HEADS["item_id"]):
        bad.append("masked-width %s" % (tuple(masked.shape),))
    if not (bool(masked[0, ITEM_A].isfinite())
            and bool(masked[0, ITEM_B].isfinite())
            and bool((masked[0, ~(m[0].bool())] < -1e8).all())):
        bad.append("masked_logits_v2 did not honour the item mask")
    # the card is a buffer (moves with the model, ships in the checkpoint);
    # the known mask is NOT model state (fix round R1: the all-zero-unknown
    # invariant is enforced in load_rule_card, a buffer nothing reads is dead
    # state)
    sd = with_cost.state_dict()
    if "rule_card" not in sd or tuple(sd["rule_card"].shape) != (
            ACTION_HEADS["item_id"], RULE_CARD_DIM):
        bad.append("rule_card-buffer %s" % (sorted(k for k in sd
                                                   if "card" in k)))
    if "rule_card_known" in sd or hasattr(with_cost, "rule_card_known"):
        bad.append("rule_card_known-still-model-state")
    # ADDITIVE head (fix round R1): the flat Linear survives next to the card
    # term; replacing it is what cost the in-corpus item top-1 (0.623 -> 0.442).
    if "item_id" not in with_cost.heads:
        bad.append("heads.item_id-missing-with-card")
    elif tuple(with_cost.heads["item_id"].weight.shape) != (
            ACTION_HEADS["item_id"], 256):
        bad.append("heads.item_id-shape %s"
                   % tuple(with_cost.heads["item_id"].weight.shape))
    # memory must stay available: the per-item bias starts at exactly zero, not
    # at a random draw, or item_id argmax would chase noise on day one
    if float(with_cost.item_bias.abs().max()) != 0.0:
        bad.append("item_bias-not-zero max=%.3f"
                   % float(with_cost.item_bias.abs().max()))
    if tuple(with_cost.item_ctx.weight.shape) != (RULE_CARD_DIM, 256):
        bad.append("item_ctx-shape %s" % (tuple(with_cost.item_ctx.weight.shape),))
    if float(with_cost.item_ctx.weight.abs().max()) != 0.0 or \
            float(with_cost.item_ctx.bias.abs().max()) != 0.0:
        bad.append("item_ctx-not-zero-initialised max=%.3e"
                   % float(with_cost.item_ctx.weight.abs().max()))
    # the init identity: card term == 0 at init, so the carded item logits ARE
    # the plain flat-head logits -- a warm start from a card-less checkpoint
    # sees the same first forward it saw before the card existed.
    if "item_id" in with_cost.heads:
        captured: dict[str, torch.Tensor] = {}
        hook = with_cost.trunk.register_forward_hook(
            lambda _m, _i, out: captured.__setitem__("h", out))
        try:
            with torch.no_grad():
                logits, _ = with_cost(grid, ent, mask, glob)
        finally:
            hook.remove()
        plain = with_cost.heads["item_id"](captured["h"])
        diff = float((logits["item_id"] - plain).abs().max())
        if diff > 1e-6:
            bad.append("carded-init-not-plain-head maxdiff=%.3e" % diff)
    return bad


def group3_cardless_isomorphism() -> list[str]:
    bad = []
    plain = CommanderPolicyV2(global_dim=16)
    if tuple(plain.heads["item_id"].weight.shape) != (
            ACTION_HEADS["item_id"], 256):
        bad.append("item_id-head %s" % tuple(plain.heads["item_id"].weight.shape))
    if plain.entity_encoder[0].in_features != ENTITY_DIM:
        bad.append("entity-in %d" % plain.entity_encoder[0].in_features)
    sd = plain.state_dict()
    if any("card" in k for k in sd):
        bad.append("card-keys-in-cardless %s" % [k for k in sd if "card" in k])
    if "item_id" not in plain.heads:
        bad.append("cardless-lost-heads.item_id")
    # A card-less state dict must reload into a card-less model with nothing
    # fresh and nothing unexpected: that is the architectural-parity statement,
    # and it fails if this Task added a parameter to the card-less path.
    report = load_model_state(CommanderPolicyV2(global_dim=16), sd)
    for key in ("fresh", "unexpected", "resized"):
        if report[key]:
            bad.append("reload-%s %s" % (key, report[key]))
    return bad


def group4_ckpt_roundtrip() -> list[str]:
    bad = []
    feats, known = load_rule_card(CARD_PATH)
    if tuple(feats.shape) != (ACTION_HEADS["item_id"], RULE_CARD_DIM):
        bad.append("card-shape %s" % tuple(feats.shape))
    if feats.dtype != torch.float32 or known.dtype != torch.bool:
        bad.append("card-dtype %s/%s" % (feats.dtype, known.dtype))
    if int(known.sum()) != 549:
        bad.append("card-known %d" % int(known.sum()))
    # no imputation: every row the builder could not resolve must be exactly 0
    if not torch.equal(feats[~known], torch.zeros_like(feats[~known])):
        bad.append("card-imputes-unknown-rows")
    # fix round R1: the card obeys the observation convention -- every column
    # of a known row inside [0,1] (raw rule quantities up to 41.7 dominated
    # the 10 normalised entity columns beside them)
    kn = feats[known]
    if float(kn.min()) < 0.0 or float(kn.max()) > 1.0:
        bad.append("card-out-of-range min=%.4f max=%.4f"
                   % (float(kn.min()), float(kn.max())))
    model = CommanderPolicyV2(global_dim=16, rule_card=feats)
    ck = {"model": model.state_dict(), "global_dim": 16,
          "rule_card": feats,
          # legacy key: checkpoints written before the fix round carry it;
          # the rebuild must IGNORE it (the model has no such buffer), not
          # resurrect it and not fail on it.
          "rule_card_known": known,
          # plain python int: every consumer loads with weights_only=True, and
          # a numpy scalar in the checkpoint makes that load fail.
          "rule_card_dim": int(RULE_CARD_DIM)}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "card.pt"
        torch.save(ck, path)
        got = torch.load(path, map_location="cpu", weights_only=True)
        rebuilt = build_policy(got, global_dim=int(got["global_dim"]))
        if not torch.equal(rebuilt.rule_card, got["rule_card"]):
            bad.append("card-bits-changed")
        if hasattr(rebuilt, "rule_card_known") or \
                "rule_card_known" in rebuilt.state_dict():
            bad.append("legacy-known-key-resurrected-as-buffer")
        report = load_model_state(rebuilt, got["model"])
        for key in ("fresh", "unexpected", "resized"):
            if report[key]:
                bad.append("reload-%s %s" % (key, report[key]))
        # the card-less checkpoint of the same build must still route to a
        # card-less model, because old checkpoints carry no card at all
        plain = {"model": CommanderPolicyV2(global_dim=16).state_dict()}
        plain_model = build_policy(plain, global_dim=16)
        if getattr(plain_model, "rule_card", None) is not None:
            bad.append("cardless-ckpt-got-a-card")
        if plain_model.rule_dim != 0:
            bad.append("cardless-rule_dim=%d" % plain_model.rule_dim)
    return bad


def group5_second_weapon() -> list[str]:
    """The 16 columns added at 29 -> 45, checked against named types."""
    bad = []
    data = np.load(CARD_PATH)
    cols = [str(c) for c in data["scalars"]]
    feats = data["feats"][:, :len(cols)]
    names = {str(n).strip().lower(): i for i, n in enumerate(data["names"])}
    col = {c: i for i, c in enumerate(cols)}
    expected = {
        # display name: {column: value}
        "guardian gi": {"aa": 0.0, "aa_any": 1.0, "secondary_aa": 1.0,
                        "secondary_range": 0.7},
        "flak track": {"aa": 0.0, "aa_any": 1.0, "secondary_aa": 1.0},
        "allied pill box": {"aa_any": 0.0, "is_base_defense": 1.0,
                            "can_be_occupied": 0.0, "max_occupants": 0.0},
        "soviet battle bunker": {"can_be_occupied": 1.0, "max_occupants": 0.5,
                                 "max_occupants_raw": 5.0},
        "ifv": {"conditional_weapons": 1.0, "weapon_count": 1.0},
    }
    for name, want in expected.items():
        i = names.get(name)
        if i is None:
            bad.append("missing-row %s" % name)
            continue
        for key, value in want.items():
            if key == "max_occupants_raw":
                got = round(float(feats[i, col["max_occupants"]]) * 10.0, 3)
            else:
                got = round(float(feats[i, col[key]]), 4)
            if abs(got - value) > 1e-3:
                bad.append("%s.%s got=%s want=%s" % (name, key, got, value))
    # Guardian GI's secondary missile is 40 damage on the 10k scale, i.e. the
    # slot is populated but a primary-only card cannot see it.
    ggi = names.get("guardian gi")
    if ggi is not None and not (
            0.003 < float(feats[ggi, col["secondary_damage"]]) < 0.005):
        bad.append("ggi.secondary_damage=%s"
                   % float(feats[ggi, col["secondary_damage"]]))
    return bad


def main() -> int:
    torch.manual_seed(0)
    groups = (("type_index", group1_type_index),
              ("card_in_graph", group2_card_in_graph),
              ("cardless_isomorphism", group3_cardless_isomorphism),
              ("ckpt_roundtrip", group4_ckpt_roundtrip),
              ("second_weapon_columns", group5_second_weapon))
    failed = False
    for name, fn in groups:
        bad = fn()
        for problem in bad:
            print("TEST_RULE_CARD_FAIL %-22s %s" % (name, problem))
        print("TEST_RULE_CARD %-22s %s" % (name, "ok" if not bad else "FAIL"))
        failed = failed or bool(bad)
    if failed:
        return 1
    print("TEST_RULE_CARD_OK groups=%d" % len(groups))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
