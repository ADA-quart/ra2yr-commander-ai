"""Evaluate a saved PPO checkpoint against the built-in AI with a greedy policy.

This path intentionally matches the native training environment:

* one fixed instance from ``instances/envN``
* ``RA2YRCPP_FASTBRIDGE=1`` and ``RA2YRCPP_FASTCMD=1``
* serve-mode DLL with in-place match restarts
* the same safe action subset used by ``ppo_train_multi_mp.py``
* greedy argmax instead of sampled actions

The first episode launches the game. Every later episode is restarted in
place; if that fails, the evaluator falls back once to a full game-process
restart. Results are written incrementally as JSON so a long evaluation can
be inspected without tailing verbose game logs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))

# These must be set before RA2Env launches the game: the DLL reads the first
# variable at process startup, while ActionExecutor reads FASTCMD on creation.
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

from env.actions import N_ACTIONS, action_names  # noqa: E402
from env.observation import GLOBAL_DIM  # noqa: E402
from env.ppo_train import ActorCritic  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


# This is the same subset used by ppo_train.py and ppo_train_multi_mp.py.
SAFE_ACTIONS = np.array([0, 5, 6, 7, 8, 9, 10], dtype=np.int64)


def _safe_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mask)
    out[SAFE_ACTIONS] = mask[SAFE_ACTIONS]
    if int(out.sum()) == 0:
        out[0] = 1
    return out


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _load_checkpoint(path: Path, dev: torch.device) -> dict[str, Any]:
    try:
        ck = torch.load(path, map_location=dev)
    except Exception:
        ck = torch.load(path, map_location=dev, weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise RuntimeError(f"checkpoint has no model state: {path}")
    return ck


def _reset_episode(env: RA2Env, first: bool) -> tuple[dict[str, Any], str]:
    """Return the next observation and the restart mechanism used."""
    if first:
        obs, _ = env.reset()
        return obs, "initial"

    if env.gm.is_game_running() and env.M is not None:
        for attempt in range(2):
            try:
                obs, _ = env.reset_inplace()
                return obs, "inplace"
            except Exception as exc:  # noqa: BLE001
                print(
                    "episode reset: in-place attempt %d failed: %s: %s"
                    % (attempt + 1, type(exc).__name__, exc),
                    flush=True,
                )
                if attempt == 0:
                    time.sleep(1.0)

    print("episode reset: falling back to full process restart", flush=True)
    try:
        env.gm.stop_game()
    except Exception as exc:  # noqa: BLE001
        print("episode reset: stop_game failed: %s" % exc, flush=True)
    env._rebuild_pending = True
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            obs, _ = env.reset()
            return obs, "process"
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(
                "episode reset: full restart attempt %d failed: %s: %s"
                % (attempt + 1, type(exc).__name__, exc),
                flush=True,
            )
            time.sleep(5.0)
    raise RuntimeError(f"cannot restart evaluation environment: {last_err}")


def _greedy_action(
    model: ActorCritic,
    obs: dict[str, Any],
    mask: np.ndarray,
    dev: torch.device,
) -> int:
    with torch.no_grad():
        grid = torch.as_tensor(
            obs["grid"], dtype=torch.float32, device=dev
        ).unsqueeze(0)
        glob = torch.as_tensor(
            obs["global"], dtype=torch.float32, device=dev
        ).unsqueeze(0)
        logits, _ = model(grid, glob)
        masked = logits[0].masked_fill(
            torch.as_tensor(mask == 0, dtype=torch.bool, device=dev),
            -1e9,
        )
        return int(torch.argmax(masked).item())


def _summarize(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    outcomes: dict[str, int] = {}
    action_counts: Counter[str] = Counter()
    for ep in episodes:
        outcome = str(ep.get("outcome", "unknown"))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
        action_counts.update(ep.get("action_counts") or {})
    lengths = [int(ep["steps"]) for ep in episodes]
    walls = [float(ep["wall_s"]) for ep in episodes]
    return {
        "games": len(episodes),
        "outcomes": outcomes,
        "wins": outcomes.get("win", 0),
        "losses": outcomes.get("loss", 0),
        "timeouts": outcomes.get("timeout", 0),
        "errors": outcomes.get("error", 0),
        "win_rate": (
            outcomes.get("win", 0) / len(episodes) if episodes else 0.0
        ),
        "mean_steps": float(np.mean(lengths)) if lengths else 0.0,
        "median_steps": float(np.median(lengths)) if lengths else 0.0,
        "min_steps": int(min(lengths)) if lengths else 0,
        "max_steps": int(max(lengths)) if lengths else 0,
        "mean_wall_s": float(np.mean(walls)) if walls else 0.0,
        "total_wall_s": float(np.sum(walls)) if walls else 0.0,
        "action_counts": dict(sorted(action_counts.items())),
    }


def _state_metrics(env: RA2Env) -> dict[str, Any] | None:
    """Best-effort end-of-episode snapshot from the old match."""
    snap = getattr(env, "_last_snap", None)
    if snap is None and getattr(env, "fs", None) is not None:
        try:
            snap = env.fs.read()
        except Exception:
            snap = None
    if snap is None:
        return None
    try:
        my_hp, enemy_hp, money, buildings = env._side_value_fast(snap)
        return {
            "frame": int(snap["frame"]),
            "my_hp": round(float(my_hp), 3),
            "enemy_hp": round(float(enemy_hp), 3),
            "money": round(float(money), 3),
            "my_buildings": int(buildings),
        }
    except Exception as exc:  # noqa: BLE001
        return {"snapshot_error": f"{type(exc).__name__}: {exc}"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument(
        "--game-dir",
        default=str(AI / "instances" / "env0"),
    )
    ap.add_argument("--port", type=int, default=14521)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--episode-max", type=int, default=1500)
    ap.add_argument("--move-cooldown", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-errors", type=int, default=3)
    ap.add_argument(
        "--output",
        default=str(AI / "runs" / "native_ppo" / "eval_basic20.json"),
    )
    args = ap.parse_args()

    if args.episodes < 1:
        raise SystemExit("--episodes must be positive")
    if args.episode_max < 1:
        raise SystemExit("--episode-max must be positive")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    dev = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = Path(args.checkpoint).resolve()
    game_dir = Path(args.game_dir).resolve()
    output = Path(args.output).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if not game_dir.is_dir():
        raise SystemExit(f"game directory not found: {game_dir}")

    ck = _load_checkpoint(checkpoint, dev)
    model = ActorCritic(N_ACTIONS, GLOBAL_DIM + 2).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    env = RA2Env(
        port=args.port,
        game_dir=str(game_dir),
        frame_skip=args.frame_skip,
        poll_frequency=args.poll,
        move_cooldown=args.move_cooldown,
        max_steps=args.episode_max,
        inplace_restart=True,
    )

    result: dict[str, Any] = {
        "status": "running",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_steps": ck.get("steps"),
        "device": str(dev),
        "game_dir": str(game_dir),
        "port": args.port,
        "episodes_requested": args.episodes,
        "episode_max": args.episode_max,
        "frame_skip": args.frame_skip,
        "poll": args.poll,
        "move_cooldown": args.move_cooldown,
        "safe_actions": SAFE_ACTIONS.tolist(),
        "environment": {
            "RA2YRCPP_POC_SAVELOAD": os.environ.get(
                "RA2YRCPP_POC_SAVELOAD"
            ),
            "RA2YRCPP_FASTBRIDGE": os.environ.get(
                "RA2YRCPP_FASTBRIDGE"
            ),
            "RA2YRCPP_FASTCMD": os.environ.get("RA2YRCPP_FASTCMD"),
            "RA2YRCPP_INPLACE_LIMIT": os.environ.get(
                "RA2YRCPP_INPLACE_LIMIT"
            ),
        },
        "config_sha256": {
            "spawn.ini": _sha256(game_dir / "spawn.ini"),
            "spawnmap.ini": _sha256(game_dir / "spawnmap.ini"),
            "ra2yrcpp.json": _sha256(game_dir / "ra2yrcpp.json"),
        },
        "episodes": [],
    }
    _write_json(output, result)

    print(
        "checkpoint steps=%s device=%s -> %d greedy episodes"
        % (ck.get("steps"), dev, args.episodes),
        flush=True,
    )
    print("output:", output, flush=True)

    consecutive_errors = 0
    exit_code = 0
    try:
        obs, reset_kind = _reset_episode(env, first=True)
        for ep_idx in range(1, args.episodes + 1):
            if ep_idx > 1:
                obs, reset_kind = _reset_episode(env, first=False)

            started = time.time()
            steps = 0
            reward = 0.0
            outcome = "running"
            terminal = False
            truncated = False
            frame = 0
            info: dict[str, Any] = {}
            error: str | None = None
            actions = Counter()
            statuses = Counter()
            start_state = _state_metrics(env)

            while not (terminal or truncated):
                try:
                    mask = _safe_mask(
                        np.asarray(env.action_masks(), dtype=np.int64)
                    )
                    action = _greedy_action(model, obs, mask, dev)
                    actions[action_names()[action]] += 1
                    obs, step_reward, terminal, truncated, info = env.step(
                        action
                    )
                    reward += float(step_reward)
                    frame = int(info.get("frame", 0) or 0)
                    status = info.get("opening") or info.get("msg")
                    if status:
                        statuses[str(status)] += 1
                except Exception as exc:  # noqa: BLE001
                    error = f"{type(exc).__name__}: {exc}"
                    outcome = "error"
                    terminal = True
                    print("episode step error:", error, flush=True)
                    break
                steps += 1

            if outcome != "error":
                outcome = str(
                    info.get("outcome")
                    or ("timeout" if truncated else "unknown")
                )
            wall_s = time.time() - started
            episode = {
                "episode": ep_idx,
                "outcome": outcome,
                "steps": steps,
                "wall_s": round(wall_s, 3),
                "reward": round(reward, 6),
                "frame": frame,
                "reset_kind": reset_kind,
                "error": error,
                "start_state": start_state,
                "end_state": _state_metrics(env),
                "action_counts": dict(sorted(actions.items())),
                "status_counts": dict(sorted(statuses.items())),
            }
            result["episodes"].append(episode)
            result["summary"] = _summarize(result["episodes"])
            _write_json(output, result)
            print(
                "eval %d/%d: %-8s steps=%d reward=%.2f wall=%.1fs reset=%s"
                % (
                    ep_idx,
                    args.episodes,
                    outcome,
                    steps,
                    reward,
                    wall_s,
                    reset_kind,
                ),
                flush=True,
            )

            if outcome == "error":
                consecutive_errors += 1
                if consecutive_errors >= args.max_errors:
                    result["status"] = "aborted_errors"
                    result["error"] = (
                        f"{consecutive_errors} consecutive step errors"
                    )
                    exit_code = 2
                    break
            else:
                consecutive_errors = 0
        else:
            result["status"] = "completed"

        result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        result["summary"] = _summarize(result["episodes"])
        _write_json(output, result)
    except Exception as exc:  # noqa: BLE001
        result["status"] = "fatal_error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        result["summary"] = _summarize(result["episodes"])
        _write_json(output, result)
        print("FATAL:", result["error"], flush=True)
        exit_code = 3
    finally:
        try:
            env.close()
        except Exception as exc:  # noqa: BLE001
            print(
                "environment close failed:",
                type(exc).__name__,
                exc,
                flush=True,
            )

    summary = _summarize(result["episodes"])
    print(
        "RESULT status=%s wins=%d/%d losses=%d timeouts=%d errors=%d "
        "mean_steps=%.1f"
        % (
            result["status"],
            summary["wins"],
            summary["games"],
            summary["losses"],
            summary["timeouts"],
            summary["errors"],
            summary["mean_steps"],
        ),
        flush=True,
    )
    print("saved:", output, flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
