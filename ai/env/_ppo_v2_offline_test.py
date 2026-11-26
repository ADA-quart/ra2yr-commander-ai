"""Offline shapes/grad smoke for train_commander_ppo_v2 (no game needed)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

from env.commander_contract import CommandMode, QueueKind  # noqa: E402
from env.commander_contract_v2 import CommanderActionV2  # noqa: E402
from env.commander_policy_v2 import CommanderPolicyV2  # noqa: E402
from env.native_commander_adapter import CommanderItem  # noqa: E402
from env.train_commander_ppo_v2 import (MASK_SIZES, ppo_update,  # noqa: E402
                                        sample_action)


class FakeBase:
    target_slots = [7]
    refinery_slots = [9]


def make_mask() -> dict:
    mask = {name: np.zeros(size, dtype=np.int8)
            for name, size in MASK_SIZES.items()}
    mask["mode"][:] = 1
    mask["group"][:] = 1
    mask["unit_slot"][5] = 1
    mask["target_slot"][7] = 1
    mask["target_slot"][9] = 1
    fine = np.zeros((512, 512), dtype=np.int8)
    fine[100:120, 140:160] = 1
    mask["target_cell"] = fine.reshape(-1)
    mask["item_id"][3] = 1
    mask["item_id"][4] = 1
    mask["repeat"][:] = 1
    mask["queue"][0] = 1
    mask["queue"][1] = 1
    mask["queue"][2] = 1
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    model = CommanderPolicyV2(global_dim=16).to(args.device).eval()
    bc_model = CommanderPolicyV2(global_dim=16).to(args.device).eval()
    bc_model.load_state_dict(model.state_dict())
    for p in bc_model.parameters():
        p.requires_grad_(False)
    obs = {
        "entities": np.zeros((512, 10), dtype=np.float32),
        "entity_mask": np.zeros((512,), dtype=bool),
        "grid": np.zeros((4, 64, 64), dtype=np.float32),
        "global": np.zeros((16,), dtype=np.float32),
    }
    obs["entity_mask"][:10] = True
    obs["entities"][:10, 0] = 1.0
    items = {
        3: CommanderItem(item_id=3, pointer_self=11, array_index=0,
                         rtti=1, kind=int(QueueKind.BUILDING)),
        4: CommanderItem(item_id=4, pointer_self=12, array_index=1,
                         rtti=2, kind=int(QueueKind.INFANTRY)),
    }
    mask = make_mask()
    samples = []
    for _ in range(20):
        s = sample_action(model, obs, mask, FakeBase(), items, args.device, 7)
        if s is None:
            print("SAMPLE_NONE")
            return 2
        action = CommanderActionV2.from_tuple(s["action"])
        assert not action.validate(), action.validate()
        assert "target_cell" in s["idx"], s["idx"]
        samples.append(s)
    modes = sorted({s["action"][0] for s in samples})
    print("MODES", modes, "counts", {m: sum(1 for s in samples
                                            if s["action"][0] == m)
                                     for m in modes})

    rng = np.random.default_rng(0)
    transitions = []
    for i, s in enumerate(samples):
        transitions.append({
            "obs": obs,
            "mask": s["mask"],
            "idx": s["idx"],
            "action": s["action"],
            "logp": s["logp"],
            "value": s["value"],
            "reward": float(rng.normal(0, 0.05)),
            "done": i == len(samples) - 1,
            "terminated": i == len(samples) - 1,
        })
    ns = argparse.Namespace(gamma=0.995, lam=0.95, reward_scale=1.0,
                            epochs=2, minibatch=8, clip=0.2,
                            value_coef=0.5, entropy=0.01, bc_kl=0.01)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    metrics = ppo_update(model, bc_model, opt, transitions, 0.0, ns,
                         args.device)
    print("UPDATE", {k: (round(v, 5) if isinstance(v, float) else v)
                     for k, v in metrics.items()})
    if not all(np.isfinite([v for v in metrics.values()
                            if isinstance(v, float)])):
        print("NONFINITE")
        return 3
    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-4)
    vo = ppo_update(model, bc_model, opt2, transitions, 0.0, ns,
                    args.device, value_only=True)
    print("UPDATE_VALUE_ONLY", {k: (round(v, 5) if isinstance(v, float)
                                    else v) for k, v in vo.items()})
    assert vo["pi"] == 0.0 and vo["ent"] == 0.0 and vo["kl_bc"] == 0.0
    if not all(np.isfinite([v for v in vo.values()
                            if isinstance(v, float)])):
        print("NONFINITE_VALUE_ONLY")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
