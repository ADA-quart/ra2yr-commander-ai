"""Multi-instance PPO for RA2Env: N game instances feed one policy.

Each RA2Env owns its own thread + asyncio loop (and its own game process /
tunnel / ws port), so steps of different instances are submitted as futures
and collected together - the per-instance frame waits overlap and total
sample throughput scales with N.

Episodes and GAE are tracked per instance (each instance's transition stream
is independent); the per-update PPO batch is the concatenation.

Usage:
    python -u env/ppo_train_multi.py --instances env1 env2 \
        [--init runs/native_ppo/v1_24k/ppo_24576.pt] [--tag m2_] \
        [--steps 256] [--updates 4]
"""
import argparse
import asyncio
import concurrent.futures as _cf
import logging
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.ppo_train import ActorCritic  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402


class _DropPyra2yrNoise(logging.Filter):
    """Drop the expected reconnect/teardown chatter (2026-10-16).

    The pyra2yr client logs a traceback for every task that dies while the
    old event loop is torn down on game restarts, plus connection retry
    warnings while a game is (re)spawning.  Thousands of these bury the real
    signal; they are churn, not failures.  Everything else stays visible.
    """

    _PAT = ("Task was destroyed", "coroutine ignored GeneratorExit",
            "Event loop is closed", "Lock is not acquired",
            "no running event loop", "failed to unpack poll results",
            "Couldn't fetch result", "connect failed")

    def filter(self, record):
        if record.exc_info and record.exc_info[0] is not None:
            if record.exc_info[0].__name__ in ("GeneratorExit",
                                               "CancelledError"):
                return False
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not any(p in msg for p in self._PAT)


logging.basicConfig(level=logging.INFO)
for _h in logging.getLogger().handlers:
    _h.addFilter(_DropPyra2yrNoise())
logging.getLogger("asyncio").addFilter(_DropPyra2yrNoise())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", default=["env1", "env2"],
                    help="instance dir names under ai/instances")
    ap.add_argument("--steps", type=int, default=256,
                    help="steps PER INSTANCE per update")
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--init-wave", type=int, default=4,
                    help="how many instances to start simultaneously at "
                         "cold start (bigger = faster, but the load-phase CPU "
                         "storm can starve match handshakes)")
    ap.add_argument("--init-wave-gap", type=float, default=15.0,
                    help="seconds between cold-start waves")
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--episode-max", type=int, default=1500)
    ap.add_argument("--inplace", action="store_true",
                    help="in-process match restart (serve-mode dll) instead "
                         "of killing the game at episode end")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--tag", default="m_")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, "instances:", args.instances, flush=True)

    ai_dir = Path(__file__).resolve().parents[1]
    envs = []
    for name in args.instances:
        idx = int(name.replace("env", ""))
        envs.append(RA2Env(port=14521 + idx,
                           game_dir=str(ai_dir / "instances" / name),
                           frame_skip=args.frame_skip,
                           poll_frequency=args.poll,
                           move_cooldown=4,
                           max_steps=args.episode_max,
                           inplace_restart=args.inplace))

    SAFE = np.array([0, 5, 6, 7, 8, 9, 10])

    def safe_mask(mask):
        m = np.zeros_like(mask)
        m[SAFE] = mask[SAFE]
        if m.sum() == 0:
            m[0] = 1
        return m

    def restart(i):
        env = envs[i]
        if getattr(env, "inplace_restart", False):
            try:
                if env.gm.is_game_running() and env.M is not None:
                    return env.reset_inplace()
            except Exception as e:  # noqa: BLE001
                print("[%s] inplace reset failed: %s: %s -> fallback"
                      % (args.instances[i], type(e).__name__, e), flush=True)
                env._rebuild_pending = True
        try:
            env.gm.stop_game()
        except Exception:
            pass
        for _ in range(3):
            try:
                return env.reset()
            except Exception as e:  # noqa: BLE001
                print("[%s] reset retry: %s" % (args.instances[i],
                                                type(e).__name__), flush=True)
                time.sleep(5)
        raise RuntimeError("cannot restart %s" % args.instances[i])

    # ---- per-instance lifecycle: "init"/"resetting" -> "ready" (or "dead") --
    # Cold start runs in background waves; the training loop below starts
    # stepping an instance as soon as ITS first reset completes.  This is
    # essential: an in-game match that is not being stepped yet is just fed
    # to the hard AI - with ShortGame the player dies in game-minutes and
    # every episode came back as "len=1, loss, 0 objects" when the whole
    # fleet waited for the slowest init (2026-10-16).  Episode restarts are
    # asynchronous too - one slow reset no longer stalls the fleet.
    obs = [None] * len(envs)
    life = ["init"] * len(envs)
    life_lock = threading.Lock()

    def _do_reset(i):
        try:
            o, _ = restart(i)
            obs[i] = o                  # write obs BEFORE flipping to ready
            with life_lock:
                life[i] = "ready"
        except Exception as e:  # noqa: BLE001
            print("[%s] reset failed permanently: %s"
                  % (args.instances[i], e), flush=True)
            with life_lock:
                life[i] = "dead"

    def _kick_reset(i):
        with life_lock:
            if life[i] in ("init", "resetting"):
                return
            life[i] = "resetting"
        threading.Thread(target=_do_reset, args=(i,), daemon=True).start()

    def _init_threads():
        wave = max(1, args.init_wave)
        for start in range(0, len(envs), wave):
            for i in range(start, min(start + wave, len(envs))):
                print("[%s] initial reset ..." % args.instances[i], flush=True)
                with life_lock:
                    life[i] = "resetting"
                th = threading.Thread(target=_do_reset, args=(i,), daemon=True)
                th.start()
            # Fire-and-forget: do NOT join this wave before starting the
            # next.  A single slow reset used to stall the whole ramp (one
            # hung retry = minutes of delay for every later instance).
            if start + wave < len(envs):
                time.sleep(args.init_wave_gap)

    threading.Thread(target=_init_threads, daemon=True).start()
    while True:
        with life_lock:
            ready = [i for i, s in enumerate(life) if s == "ready"]
        if ready:
            break
        time.sleep(0.5)
    gdim = obs[ready[0]]["global"].shape[0]
    n_actions = envs[0].action_space.n
    model = ActorCritic(n_actions, gdim).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    if args.init:
        try:
            ck = torch.load(args.init, map_location=dev)
        except Exception:
            ck = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        print("warm-start:", args.init, "from steps", ck.get("steps"),
              flush=True)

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

    n_env = len(envs)
    recent_rets = deque(maxlen=40)
    ep_ret = [0.0] * n_env
    ep_len = [0] * n_env
    n_eps_env = [0] * n_env
    t_all = time.time()
    total_steps = 0
    inflight = [None] * n_env

    for upd in range(1, args.updates + 1):
        buf = [dict(g=[], gl=[], a=[], lp=[], v=[], r=[], d=[], m=[])
               for _ in range(n_env)]
        # ---- concurrent rollout with per-env in-flight steps --------------
        # Each instance owns at most ONE in-flight step (persisted across
        # updates).  Every tick collects whatever finished without blocking
        # and fires new steps for free instances.  The old design gathered
        # each round with a shared 30 s deadline: one slow step (e.g. the
        # ~40 s MCV deploy inside the first step of every episode) dragged
        # whole rounds to the timeout - an m64 update did not finish in
        # 49 minutes (2026-10-16).  Slow instances now just miss ticks.
        upd_steps = 0
        target = args.steps * n_env

        def _record(i, a, lp, v, mask, r, term, trunc, info, obs2):
            nonlocal total_steps, upd_steps
            b = buf[i]
            b["g"].append(obs[i]["grid"])
            b["gl"].append(obs[i]["global"])
            b["a"].append(a)
            b["lp"].append(lp)
            b["v"].append(v)
            b["r"].append(r)
            b["d"].append(bool(term or trunc))
            b["m"].append(mask)
            total_steps += 1
            upd_steps += 1
            ep_ret[i] += r
            ep_len[i] += 1
            obs[i] = obs2
            if term or trunc:
                recent_rets.append(ep_ret[i])
                n_eps_env[i] += 1
                print("  [%s] episode %d: len=%d ret=%.2f outcome=%s"
                      % (args.instances[i], n_eps_env[i], ep_len[i],
                         ep_ret[i], info.get("outcome")), flush=True)
                ep_ret[i] = 0.0
                ep_len[i] = 0
                _kick_reset(i)

        while upd_steps < target:
            # 1) collect finished steps (non-blocking)
            for i in range(n_env):
                it = inflight[i]
                if it is None or not it[0].done():
                    continue
                fut, mask, a, lp, v = it
                inflight[i] = None
                if life[i] != "ready":
                    continue
                try:
                    obs2, r, term, trunc, info = fut.result(timeout=0.1)
                except Exception as e:  # noqa: BLE001
                    print("[%s] step error: %s - restarting"
                          % (args.instances[i], type(e).__name__), flush=True)
                    _kick_reset(i)
                    continue
                _record(i, a, lp, v, mask, r, term, trunc, info, obs2)
            # 2) fire new steps for free, ready instances
            for i in range(n_env):
                if inflight[i] is not None:
                    continue
                with life_lock:
                    if life[i] != "ready":
                        continue
                env = envs[i]
                mask = safe_mask(np.asarray(env.action_masks()))
                a, lp, v = act(*tensorize(obs[i]), mask)
                fut = asyncio.run_coroutine_threadsafe(
                    env._async_step(a), env._loop)
                inflight[i] = (fut, mask, a, lp, v)
            time.sleep(0.01)

        # ---- per-env GAE, merged batch ----
        tgs, tgls, tas, tlps, trs, tms, tadvs = [], [], [], [], [], [], []
        for i in range(n_env):
            b = buf[i]
            n = len(b["r"])
            if n == 0:
                continue
            with torch.no_grad():
                gT, glT = tensorize(obs[i])
                _, v_last = model(gT.unsqueeze(0), glT.unsqueeze(0))
                v_last = float(v_last.item())
            advs = np.zeros(n, dtype=np.float32)
            last = 0.0
            for t in range(n - 1, -1, -1):
                nv = v_last if t == n - 1 else b["v"][t + 1]
                nnt = 0.0 if b["d"][t] else 1.0
                delta = b["r"][t] + 0.99 * nv * nnt - b["v"][t]
                last = delta + 0.99 * 0.95 * nnt * last
                advs[t] = last
            tgs.append(np.stack(b["g"]))
            tgls.append(np.stack(b["gl"]))
            tas.append(b["a"])
            tlps.append(b["lp"])
            trs.append(advs + np.asarray(b["v"], dtype=np.float32))
            tms.append(np.stack(b["m"]))
            tadvs.append(advs)
        if not tas:
            print("update %d: no samples" % upd, flush=True)
            continue

        tg = torch.as_tensor(np.concatenate(tgs), device=dev)
        tgl = torch.as_tensor(np.concatenate(tgls), device=dev)
        ta = torch.as_tensor(np.concatenate(tas), device=dev)
        tlp = torch.as_tensor(np.concatenate(tlps), dtype=torch.float32,
                              device=dev)
        tm = torch.as_tensor(np.concatenate(tms), device=dev)
        tadv = torch.as_tensor(np.concatenate(tadvs), device=dev)
        tret = torch.as_tensor(np.concatenate(trs), device=dev)
        tadv = (tadv - tadv.mean()) / (tadv.std() + 1e-8)

        n = len(ta)
        pl = vl = el = 0.0
        for _ in range(4):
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
                loss = pi_loss + 0.5 * v_loss - 0.01 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                pl, vl, el = float(pi_loss), float(v_loss), float(ent)

        sps = total_steps / (time.time() - t_all)
        mr = float(np.mean(recent_rets)) if recent_rets else float("nan")
        print("update %d/%d | steps=%d (%.1f/s across %d envs) eps=%s "
              "ret_mean=%.2f | pi=%.3f v=%.3f ent=%.3f"
              % (upd, args.updates, total_steps, sps, n_env,
                 ",".join(str(x) for x in n_eps_env), mr, pl, vl, el),
              flush=True)
        run_dir = Path(__file__).resolve().parents[1] / "runs" / "native_ppo"
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt = run_dir / ("ppo_%s%d.pt" % (args.tag, total_steps))
        torch.save({"upd": upd, "steps": total_steps,
                    "model": model.state_dict(), "args": vars(args)}, ckpt)
        print("saved", ckpt, flush=True)

    for env in envs:
        env.close()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
