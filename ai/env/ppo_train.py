"""Minimal PPO training loop for RA2Env on a single original-engine instance.

Usage:
    python -u env/ppo_train.py [--game-dir instances/env0] [--port 14521]
                               [--steps 1024] [--updates 2] [--frame-skip 10]
                               [--poll 30]
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.ra2_env import RA2Env  # noqa: E402
from env.macro_policy import MacroActorCritic  # noqa: E402


class ActorCritic(nn.Module):
    def __init__(self, n_actions: int, gdim: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(9, 32, 5, stride=2), nn.ReLU(),      # 64 -> 30
            nn.Conv2d(32, 64, 3, stride=2), nn.ReLU(),     # -> 14
            nn.Conv2d(64, 64, 3, stride=2), nn.ReLU(),     # -> 6
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(64 * 16 + gdim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
        )
        self.pi = nn.Linear(256, n_actions)
        self.v = nn.Linear(256, 1)

    def forward(self, g, gl):
        h = self.mlp(torch.cat([self.cnn(g), gl], dim=1))
        return self.pi(h), self.v(h).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir",
                    default=r"C:\Projects\hsjj\ai\instances\env0")
    ap.add_argument("--port", type=int, default=14521)
    ap.add_argument("--steps", type=int, default=1024)
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--episode-max", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None,
                    help="checkpoint .pt to warm-start the model from")
    ap.add_argument("--tag", default="",
                    help="prefix for checkpoint filenames (e.g. r2_)")
    ap.add_argument("--policy-arch", choices=["legacy", "macro"],
                    default="legacy")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, flush=True)

    env = RA2Env(port=args.port, game_dir=args.game_dir,
                 frame_skip=args.frame_skip, poll_frequency=args.poll,
                 move_cooldown=4, max_steps=args.episode_max)
    obs, info = env.reset()
    gdim = obs["global"].shape[0]
    n_actions = env.action_space.n
    if args.policy_arch == "macro":
        model = MacroActorCritic(n_actions, gdim).to(dev)
    else:
        model = ActorCritic(n_actions, gdim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.init:
        try:
            ck = torch.load(args.init, map_location=dev)
        except Exception:
            ck = torch.load(args.init, map_location=dev,
                            weights_only=False)
        model.load_state_dict(ck["model"])
        print("warm-start:", args.init, "from steps", ck.get("steps"),
              flush=True)
    print("obs grid", obs["grid"].shape, "global", obs["global"].shape,
          "actions", n_actions, flush=True)

    def tensorize(ob):
        return (torch.as_tensor(ob["grid"], dtype=torch.float32, device=dev),
                torch.as_tensor(ob["global"], dtype=torch.float32, device=dev))

    def act(g, gl, mask):
        with torch.no_grad():
            logits, v = model(g.unsqueeze(0), gl.unsqueeze(0))
            logits[0, mask == 0] = -1e9
            dist = torch.distributions.Categorical(logits=logits[0])
            a = dist.sample()
            return a.item(), float(dist.log_prob(a)), float(v.item())

    # Safety set for the first training loop: actions proven stable in the
    # rollout smokes. The engine crashed inside HouseClass::CanBuild ->
    # DynamicVectorClass::Copy (0x477A38, null vector ptr) when the random
    # policy exercised the colder paths (BUILD_*/SELL/REPAIR/ENTER_TRANSPORT);
    # bisecting the exact trigger is a separate RE task.
    SAFE_ACTIONS = np.array([0, 5, 6, 7, 8, 9, 10])

    def safe_mask(mask):
        m = np.zeros_like(mask)
        m[SAFE_ACTIONS] = mask[SAFE_ACTIONS]
        if m.sum() == 0:
            m[0] = 1
        return m

    def restart():
        try:
            env.gm.stop_game()
        except Exception:
            pass
        for _ in range(3):
            try:
                return env.reset()
            except Exception as e:  # noqa: BLE001
                print("reset retry:", type(e).__name__, flush=True)
                time.sleep(5)
        raise RuntimeError("cannot restart match")

    recent_rets = deque(maxlen=20)
    ep_ret, ep_len, n_eps = 0.0, 0, 0
    t_all = time.time()
    total_steps = 0

    for upd in range(1, args.updates + 1):
        bg, bgl, ba, blp, br, bd, bm, bv = [], [], [], [], [], [], [], []
        for _ in range(args.steps):
            g0, gl0 = tensorize(obs)
            mask = safe_mask(np.asarray(env.action_masks()))
            a, lp, v = act(g0, gl0, mask)
            try:
                obs2, r, term, trunc, step_info = env.step(a)
            except Exception as e:  # noqa: BLE001
                print("step error:", type(e).__name__, "- restarting", flush=True)
                obs, _ = restart()
                continue
            bg.append(obs["grid"]); bgl.append(obs["global"])
            ba.append(a); blp.append(lp); br.append(r); bv.append(v)
            bm.append(mask)
            bd.append(bool(term or trunc))
            total_steps += 1
            ep_ret += r
            ep_len += 1
            obs = obs2
            if term or trunc:
                recent_rets.append(ep_ret)
                n_eps += 1
                print("  episode %d: len=%d ret=%.2f frame=%s"
                      % (n_eps, ep_len, ep_ret, step_info.get("frame")),
                      flush=True)
                ep_ret, ep_len = 0.0, 0
                obs, _ = restart()

        # ---- GAE ----
        with torch.no_grad():
            gT, glT = tensorize(obs)
            _, v_last = model(gT.unsqueeze(0), glT.unsqueeze(0))
            v_last = float(v_last.item())
        advs = np.zeros(len(br), dtype=np.float32)
        last = 0.0
        for t in range(len(br) - 1, -1, -1):
            nv = v_last if t == len(br) - 1 else bv[t + 1]
            nnt = 0.0 if bd[t] else 1.0
            delta = br[t] + args.gamma * nv * nnt - bv[t]
            last = delta + args.gamma * args.gae_lambda * nnt * last
            advs[t] = last
        rets = advs + np.asarray(bv, dtype=np.float32)

        tg = torch.as_tensor(np.stack(bg), device=dev)
        tgl = torch.as_tensor(np.stack(bgl), device=dev)
        ta = torch.as_tensor(ba, device=dev)
        tlp = torch.as_tensor(blp, dtype=torch.float32, device=dev)
        tm = torch.as_tensor(np.stack(bm), device=dev)
        tadv = torch.as_tensor(advs, device=dev)
        tret = torch.as_tensor(rets, device=dev)
        tadv = (tadv - tadv.mean()) / (tadv.std() + 1e-8)

        n = len(ba)
        pl = vl = el = 0.0
        for _ in range(4):                       # epochs
            idx = torch.randperm(n, device=dev)
            for s in range(0, n, 64):
                mb = idx[s:s + 64]
                logits, v = model(tg[mb], tgl[mb])
                logits = logits.masked_fill(tm[mb] == 0, -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                lp = dist.log_prob(ta[mb])
                ratio = torch.exp(lp - tlp[mb])
                a1 = ratio * tadv[mb]
                a2 = torch.clamp(ratio, 0.8, 1.2) * tadv[mb]
                pi_loss = -torch.min(a1, a2).mean()
                v_loss = ((v - tret[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + 0.5 * v_loss - args.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                pl, vl, el = (float(pi_loss), float(v_loss), float(ent))

        sps = total_steps / (time.time() - t_all)
        mr = float(np.mean(recent_rets)) if recent_rets else float("nan")
        print("update %d/%d | steps=%d (%.1f/s) eps=%d ret_mean=%.2f | "
              "pi=%.3f v=%.3f ent=%.3f"
              % (upd, args.updates, total_steps, sps, n_eps, mr,
                 pl, vl, el), flush=True)

        # ---- checkpoint ----
        run_dir = Path(__file__).resolve().parents[1] / "runs" / "native_ppo"
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt = run_dir / ("ppo_%s%d.pt" % (args.tag, total_steps))
        torch.save({
            "upd": upd,
            "steps": total_steps,
            "model": model.state_dict(),
            "args": vars(args),
        }, ckpt)
        print("saved", ckpt, flush=True)

    env.close()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
