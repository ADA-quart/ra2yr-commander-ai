"""Record Native macro decisions for a first behavior-cloning dataset.

The teacher is intentionally simple: the existing RA2Env scripted opening
handles base construction and unit production, while this policy labels the
military decision (hold/defend/push/scout).  The resulting state/action pairs
are a safe bootstrap dataset, not a claim that the teacher is strong.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

from env.actions import Action, N_ACTIONS  # noqa: E402
from env import ra2_types as T  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


def _distance(a, b) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def teacher_action(env: RA2Env, state, attack_min: int,
                   defend_min: int) -> tuple[int, str]:
    units = T.my_units(state)
    if not units:
        return int(Action.NOOP), "no-units"
    enemies = T.enemy_objects(state)
    if not enemies:
        return int(Action.SCOUT), "scout"
    cy = T.my_conyard(state, env.M.state)
    if cy is not None:
        near = [e for e in enemies
                if _distance(e.coordinates, cy.coordinates) < 22 * 256]
        if near:
            return int(Action.DEFEND), "defend-base"
    if len(units) < defend_min:
        return int(Action.HOLD), "hold-low"
    if len(units) >= attack_min:
        return int(Action.ATTACK), "push"
    # Enemies exist but are not threatening the base: conserve the army
    # instead of dumping long DEFEND sequences into the BC set.
    return int(Action.HOLD), "hold-screen"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(AI / "instances" / "env127"))
    ap.add_argument("--port", type=int, default=14648)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--attack-min", type=int, default=8)
    ap.add_argument("--defend-min", type=int, default=6)
    ap.add_argument("--out", default=str(AI / "runs" / "bc_teacher_v0.npz"))
    args = ap.parse_args()

    env = RA2Env(
        port=args.port,
        game_dir=str(Path(args.game_dir).resolve()),
        frame_skip=10,
        poll_frequency=30,
        move_cooldown=4,
        max_steps=args.steps,
    )
    grids: list[np.ndarray] = []
    globs: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    frames: list[int] = []
    reasons: list[str] = []
    started = time.time()
    try:
        obs, _ = env.reset()
        state = env.M.state.s
        for step in range(args.steps):
            mask = env.executor.mask(state)
            action, reason = teacher_action(
                env, state, args.attack_min, args.defend_min)
            if int(action) >= N_ACTIONS or mask[int(action)] == 0:
                action, reason = int(Action.NOOP), "mask-fallback"
            grids.append(np.asarray(obs["grid"], dtype=np.float32))
            globs.append(np.asarray(obs["global"], dtype=np.float32))
            masks.append(np.asarray(mask, dtype=np.int8))
            actions.append(int(action))
            reasons.append(reason)
            frames.append(int(getattr(state, "current_frame", 0) or 0))

            obs, reward, term, trunc, info = env.step(action)
            rewards.append(float(reward))
            state = env.M.state.s
            if step % 100 == 0:
                print("BC_RECORD step=%d frame=%d action=%s reason=%s "
                      "reward=%.4f %s"
                      % (step, frames[-1], Action(action).name, reason,
                         float(reward), info.get("msg", "")), flush=True)
            if term or trunc:
                print("BC_RECORD_END step=%d frame=%d term=%s trunc=%s"
                      % (step, frames[-1], term, trunc), flush=True)
                break
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out,
            grid=np.asarray(grids, dtype=np.float32),
            global_=np.asarray(globs, dtype=np.float32),
            mask=np.asarray(masks, dtype=np.int8),
            action=np.asarray(actions, dtype=np.int64),
            reward=np.asarray(rewards, dtype=np.float32),
            frame=np.asarray(frames, dtype=np.int64),
            reason=np.asarray(reasons),
        )
        print("BC_DATASET_OK samples=%d path=%s wall=%.1fs"
              % (len(actions), out, time.time() - started), flush=True)
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
