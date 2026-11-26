"""Evaluate the first BC macro policy in a short Native env127 rollout."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

from env.actions import Action, N_ACTIONS, action_names  # noqa: E402
from env.macro_policy import MacroActorCritic, MacroPolicy  # noqa: E402
from env.ppo_train import ActorCritic  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(AI / "runs" / "bc_macro_v0.pt"))
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env127"))
    ap.add_argument("--port", type=int, default=14648)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--arch", choices=["auto", "macro", "macro_ac",
                                      "actorcritic"],
                    default="auto")
    ap.add_argument("--out", default=str(AI / "runs" / "eval_bc_native_v0.json"))
    args = ap.parse_args()

    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    arch = args.arch
    if arch == "auto":
        arch = ck.get("arch", "actorcritic"
                      if any(k.startswith("pi.") for k in ck["model"])
                      else "macro")
    gdim = ck.get("global_dim")
    if gdim is None and arch == "actorcritic":
        gdim = int(ck["model"]["mlp.0.weight"].shape[1]) - 64 * 16
    if gdim is None:
        gdim = 22
    if arch == "macro_ac":
        model = MacroActorCritic(N_ACTIONS, int(gdim))
    elif arch == "actorcritic":
        model = ActorCritic(N_ACTIONS, int(gdim))
    else:
        model = MacroPolicy(global_dim=int(gdim))
    model.load_state_dict(ck["model"])
    model.eval()
    env = RA2Env(
        port=args.port,
        game_dir=str(Path(args.game_dir).resolve()),
        frame_skip=10,
        poll_frequency=30,
        move_cooldown=4,
        max_steps=args.steps,
    )
    counts = Counter()
    rewards = []
    frames = []
    started = time.time()
    try:
        obs, _ = env.reset()
        state = env.M.state.s
        for step in range(args.steps):
            mask_np = env.executor.mask(state)
            grid = torch.from_numpy(np.asarray(obs["grid"])[None])
            glob = torch.from_numpy(np.asarray(obs["global"])[None])
            mask = torch.from_numpy(np.asarray(mask_np)[None])
            with torch.no_grad():
                if arch in ("actorcritic", "macro_ac"):
                    logits, _ = model(grid, glob)
                else:
                    logits = model(grid, glob)
                logits = logits.masked_fill(mask <= 0, -1e9)
                action = int(logits.argmax(1).item())
            if action >= N_ACTIONS or mask_np[action] == 0:
                action = int(Action.NOOP)
            counts[Action(action).name] += 1
            obs, reward, term, trunc, info = env.step(action)
            state = env.M.state.s
            rewards.append(float(reward))
            frames.append(int(getattr(state, "current_frame", 0) or 0))
            if step % 50 == 0:
                print("BC_EVAL step=%d frame=%d action=%s reward=%.4f msg=%s"
                      % (step, frames[-1], Action(action).name,
                         float(reward), info.get("msg", "")), flush=True)
            if term or trunc:
                print("BC_EVAL_END step=%d frame=%d term=%s trunc=%s"
                      % (step, frames[-1], term, trunc), flush=True)
                break
        result = {
            "steps": len(rewards),
            "frames": frames[-1] if frames else 0,
            "wall_seconds": time.time() - started,
            "actions": dict(counts),
            "reward_sum": float(sum(rewards)),
            "reward_mean": float(np.mean(rewards)) if rewards else 0.0,
            "model": args.model,
        }
        out = Path(args.out)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print("BC_EVAL_OK", json.dumps(result, ensure_ascii=False),
              flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
