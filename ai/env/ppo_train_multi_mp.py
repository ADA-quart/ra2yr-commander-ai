"""Phase 4: multi-process PPO sampling for the RA2 farm (GIL breaker).

Main process : policy on GPU, PPO updates, checkpoints, weight broadcast.
Workers      : one process per env-group (K envs as threads => each worker
               has its own GIL), local CPU policy copy for action selection.
Exchange     : workers save their rollout to runs/native_ppo/mp_<w>_<u>.pt
               and send only control messages via mp.Queue; main broadcasts
               the new state_dict bytes after each update.

Run (PowerShell, before launching):
  $env:RA2YRCPP_POC_SAVELOAD='serve'; $env:RA2YRCPP_FASTBRIDGE='1'; $env:RA2YRCPP_FASTCMD='1'
  # optional intermediate fast-loop: $env:RA2YRCPP_FASTLOOP='1'
  python -u env\\ppo_train_multi_mp.py --workers 2 \
      --instances env12 env13 env14 env15 --steps 64 --updates 4 --tag mp_
"""
import argparse
import asyncio
import io
import multiprocessing as mp
import sys
import threading
import time
from pathlib import Path
from queue import Empty

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from env.actions import N_ACTIONS  # noqa: E402
from env.observation import GLOBAL_DIM  # noqa: E402
from env.ppo_train import ActorCritic  # noqa: E402
from env.macro_policy import MacroActorCritic  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402
from env.game_manager import GameManager  # noqa: E402

AI = Path(__file__).resolve().parents[1]
RUN = AI / "runs" / "native_ppo"
SAFE = np.array([0, 5, 6, 7, 8, 9, 10])
GDIM = GLOBAL_DIM + 2


def safe_mask(mask):
    m = np.zeros_like(mask)
    m[SAFE] = mask[SAFE]
    if m.sum() == 0:
        m[0] = 1
    return m


def _dumps(state_dict) -> bytes:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return buf.getvalue()


# --------------------------------------------------------------------------
# worker process
# --------------------------------------------------------------------------
def worker_main(wid: int, names, args, state_q, ctrl_q,
                recycle_lock=None, recycle_last=None) -> None:
    torch.set_num_threads(2)
    envs = []
    worker_recycle_lock = threading.Semaphore(1)
    for i, name in enumerate(names):
        idx = int(name.replace("env", ""))
        envs.append(RA2Env(port=14521 + idx,
                           game_dir=str(AI / "instances" / name),
                           frame_skip=args.frame_skip,
                           poll_frequency=args.poll,
                           move_cooldown=4,
                           max_steps=args.episode_max + i * args.episode_jitter,
                           inplace_restart=True))
    for env in envs:
        env.process_recycle_lock = recycle_lock
        env.process_recycle_worker_lock = worker_recycle_lock
        env.process_recycle_last = recycle_last
        env.process_recycle_gap = args.recycle_gap
    n_env = len(envs)
    obs = [None] * n_env
    life = ["init"] * n_env
    life_lock = threading.Lock()
    # A per-env lock prevents the same env from resetting twice at once, but
    # does not let one slow reset block the other three envs in this worker.
    # The old worker-wide semaphore caused w3's env12-15 to stop producing
    # episodes whenever one instance hit a 45 s restart timeout.
    worker_reset_locks = [threading.Semaphore(1) for _ in range(n_env)]

    def restart(i):
        # Keep the other envs serving rollouts while one env is resetting.
        with worker_reset_locks[i]:
            env = envs[i]
            if getattr(env, "inplace_restart", False):
                try:
                    if env.gm.is_game_running() and env.M is not None:
                        return env.reset_inplace()
                except Exception as e:  # noqa: BLE001
                    print("[w%d %s] inplace reset failed: %s: %s -> retry once"
                          % (wid, names[i], type(e).__name__, e), flush=True)
                    time.sleep(1.0)
                    try:
                        if env.gm.is_game_running() and env.M is not None:
                            return env.reset_inplace()
                    except Exception as e2:  # noqa: BLE001
                        e = e2
                    print("[w%d %s] inplace reset failed: %s: %s -> fallback"
                          % (wid, names[i], type(e).__name__, e), flush=True)
                    env._rebuild_pending = True
            try:
                env.gm.stop_game()
            except Exception:
                pass
            for _ in range(3):
                try:
                    return env.reset()
                except Exception as e:  # noqa: BLE001
                    print("[w%d %s] reset retry: %s"
                          % (wid, names[i], type(e).__name__), flush=True)
                    time.sleep(5)
            raise RuntimeError("cannot restart %s" % names[i])

    def _do_reset(i):
        for attempt in range(3):
            try:
                o, _ = restart(i)
                obs[i] = o
                with life_lock:
                    life[i] = "ready"
                return
            except Exception as e:  # noqa: BLE001
                print(
                    "[w%d %s] reset attempt %d/3 failed: %s"
                    % (wid, names[i], attempt + 1, e),
                    flush=True,
                )
                if attempt < 2:
                    try:
                        envs[i].gm.stop_game()
                    except Exception:
                        pass
                    envs[i]._rebuild_pending = True
                    time.sleep(5.0 * (attempt + 1))
        with life_lock:
            life[i] = "dead"

    def _kick_reset(i):
        with life_lock:
            if life[i] in ("init", "resetting"):
                return
            life[i] = "resetting"
        threading.Thread(target=_do_reset, args=(i,), daemon=True).start()

    def _init_threads():
        if wid and getattr(args, "init_worker_gap", 0.0) > 0:
            time.sleep(wid * args.init_worker_gap)
        wave = max(1, args.init_wave)
        for start in range(0, n_env, wave):
            for i in range(start, min(start + wave, n_env)):
                print("[w%d %s] initial reset ..."
                      % (wid, names[i]), flush=True)
                with life_lock:
                    life[i] = "resetting"
                threading.Thread(target=_do_reset, args=(i,),
                                 daemon=True).start()
            if start + wave < n_env:
                time.sleep(args.init_wave_gap)

    threading.Thread(target=_init_threads, daemon=True).start()
    while True:
        with life_lock:
            if any(s == "ready" for s in life):
                break
        time.sleep(0.5)

    if getattr(args, "policy_arch", "legacy") == "macro":
        model = MacroActorCritic(N_ACTIONS, GDIM)
    else:
        model = ActorCritic(N_ACTIONS, GDIM)
    msg = state_q.get()
    model.load_state_dict(torch.load(io.BytesIO(msg["state"]),
                                     map_location="cpu"))
    model.eval()
    upd = int(msg["update"])
    n_eps = [0] * n_env
    ep_ret = [0.0] * n_env
    ep_len = [0] * n_env
    rets_log = []

    def tensorize(ob):
        return (torch.as_tensor(ob["grid"], dtype=torch.float32),
                torch.as_tensor(ob["global"], dtype=torch.float32))

    def act(g, gl, mask):
        with torch.no_grad():
            logits, v = model(g.unsqueeze(0), gl.unsqueeze(0))
            logits[0, mask == 0] = -1e9
            dist = torch.distributions.Categorical(logits=logits[0])
            a = dist.sample()
            return a.item(), float(dist.log_prob(a)), float(v.item())

    while True:
        buf = [dict(g=[], gl=[], a=[], lp=[], v=[], r=[], d=[], m=[])
               for _ in range(n_env)]
        inflight = [None] * n_env
        upd_steps = 0
        target = args.steps * n_env

        def _record(i, a, lp, v, mask, r, term, trunc, info, obs2):
            nonlocal upd_steps
            b = buf[i]
            b["g"].append(obs[i]["grid"])
            b["gl"].append(obs[i]["global"])
            b["a"].append(a)
            b["lp"].append(lp)
            b["v"].append(v)
            b["r"].append(r)
            b["d"].append(bool(term or trunc))
            b["m"].append(mask)
            upd_steps += 1
            ep_ret[i] += r
            ep_len[i] += 1
            obs[i] = obs2
            if term or trunc:
                n_eps[i] += 1
                rets_log.append(ep_ret[i])
                print("  [w%d %s] episode %d: len=%d ret=%.2f outcome=%s"
                      % (wid, names[i], n_eps[i], ep_len[i], ep_ret[i],
                         info.get("outcome")), flush=True)
                ep_ret[i] = 0.0
                ep_len[i] = 0
                _kick_reset(i)

        while upd_steps < target:
            for i in range(n_env):
                it = inflight[i]
                if it is None or not it[0].done():
                    continue
                fut, mask, a, lp, v = it
                inflight[i] = None
                with life_lock:
                    if life[i] != "ready":
                        continue
                try:
                    obs2, r, term, trunc, info = fut.result(timeout=0.1)
                except Exception as e:  # noqa: BLE001
                    print("[w%d %s] step error: %s - restarting"
                          % (wid, names[i], type(e).__name__), flush=True)
                    _kick_reset(i)
                    continue
                _record(i, a, lp, v, mask, r, term, trunc, info, obs2)
            for i in range(n_env):
                if inflight[i] is not None:
                    continue
                with life_lock:
                    if life[i] != "ready":
                        continue
                mask = safe_mask(np.asarray(envs[i].action_masks()))
                a, lp, v = act(*tensorize(obs[i]), mask)
                fut = asyncio.run_coroutine_threadsafe(
                    envs[i]._async_step(a), envs[i]._loop)
                inflight[i] = (fut, mask, a, lp, v)
            time.sleep(0.01)

        # per-env GAE, merged
        tgs, tgls, tas, tlps, tadvs, trs, tms = [], [], [], [], [], [], []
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
                delta = b["r"][t] + args.gamma * nv * nnt - b["v"][t]
                last = delta + args.gamma * args.gae_lambda * nnt * last
                advs[t] = last
            tgs.append(np.stack(b["g"]))
            tgls.append(np.stack(b["gl"]))
            tas.append(np.asarray(b["a"], dtype=np.int64))
            tlps.append(np.asarray(b["lp"], dtype=np.float32))
            tadvs.append(advs)
            trs.append(advs + np.asarray(b["v"], dtype=np.float32))
            tms.append(np.stack(b["m"]))
        if not tas:
            ctrl_q.put({"wid": wid, "update": upd + 1, "path": None,
                        "steps": 0, "eps": [0] * n_env, "rets": []})
        else:
            path = RUN / ("mp_%d_%d.pt" % (wid, upd + 1))
            torch.save({
                "g": torch.from_numpy(np.concatenate(tgs)),
                "gl": torch.from_numpy(np.concatenate(tgls)),
                "a": torch.from_numpy(np.concatenate(tas)),
                "lp": torch.from_numpy(np.concatenate(tlps)),
                "adv": torch.from_numpy(np.concatenate(tadvs)),
                "ret": torch.from_numpy(np.concatenate(trs)),
                "m": torch.from_numpy(np.concatenate(tms)),
            }, path)
            ctrl_q.put({"wid": wid, "update": upd + 1, "path": str(path),
                        "steps": upd_steps, "eps": list(n_eps),
                        "rets": rets_log[-20:]})
        rets_log.clear()
        # If the main loop ran ahead during a slow rollout, skip obsolete
        # weight broadcasts and resume from the newest policy immediately.
        msg = state_q.get()
        while True:
            try:
                newer = state_q.get_nowait()
            except Empty:
                break
            msg = newer
        if msg.get("stop"):
            break
        model.load_state_dict(torch.load(io.BytesIO(msg["state"]),
                                         map_location="cpu"))
        upd = max(upd, int(msg["update"]))

    for env in envs:
        env.close()


# --------------------------------------------------------------------------
# main process
# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=128,
                    help="steps per env per update")
    ap.add_argument("--updates", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.999,
                    help="discount for long RTS episodes")
    ap.add_argument("--gae-lambda", type=float, default=0.99,
                    help="GAE lambda for delayed terminal credit")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--bc-anchor", default=None,
                    help="BC policy checkpoint for a KL anchor (default: --init)")
    ap.add_argument("--kl-coef", type=float, default=0.0)
    ap.add_argument("--ent-floor", type=float, default=0.0)
    ap.add_argument("--ent-floor-coef", type=float, default=0.5)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--episode-max", type=int, default=1500)
    ap.add_argument("--episode-jitter", type=int, default=24,
                    help="per-env episode horizon stagger in steps")
    ap.add_argument("--init-wave", type=int, default=2)
    ap.add_argument("--init-wave-gap", type=float, default=10.0)
    ap.add_argument("--init-worker-gap", type=float, default=10.0,
                    help="stagger first reset wave between workers")
    ap.add_argument("--first-update-timeout", type=float, default=300.0,
                    help="cold-start grace for the first rollout round")
    ap.add_argument("--update-timeout", type=float, default=180.0,
                    help="wall-clock grace for a non-first rollout round")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--base-steps", type=int, default=None,
                    help="override checkpoint step counter (default: --init)")
    ap.add_argument("--recycle-gap", type=float, default=8.0,
                    help="minimum wall-clock seconds between process recycles")
    ap.add_argument("--tag", default="mp_")
    ap.add_argument("--policy-arch", choices=["legacy", "macro"],
                    default="legacy")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, "workers:", args.workers, flush=True)
    RUN.mkdir(parents=True, exist_ok=True)

    if args.policy_arch == "macro":
        model = MacroActorCritic(N_ACTIONS, GDIM).to(dev)
    else:
        model = ActorCritic(N_ACTIONS, GDIM).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    base_steps = 0
    if args.init:
        try:
            ck = torch.load(args.init, map_location=dev)
        except Exception:
            ck = torch.load(args.init, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        base_steps = int(ck.get("steps", 0))
        print("warm-start:", args.init, "from steps", ck.get("steps"),
              flush=True)
    if args.base_steps is not None:
        base_steps = args.base_steps

    ref_model = None
    anchor_path = args.bc_anchor or args.init
    if anchor_path:
        try:
            rck = torch.load(anchor_path, map_location=dev)
        except Exception:
            rck = torch.load(anchor_path, map_location=dev,
                             weights_only=False)
        if args.policy_arch == "macro":
            ref_model = MacroActorCritic(N_ACTIONS, GDIM).to(dev)
        else:
            ref_model = ActorCritic(N_ACTIONS, GDIM).to(dev)
        ref_model.load_state_dict(rck["model"])
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        print("bc-anchor:", anchor_path, flush=True)

    groups = [list(g) for g in np.array_split(np.array(args.instances),
                                              args.workers)]
    ctrl_q = mp.Queue()
    state_qs = [mp.Queue() for _ in range(args.workers)]
    recycle_lock = mp.Lock()
    recycle_last = mp.Value("d", 0.0)
    procs = []
    for w in range(args.workers):
        p = mp.Process(target=worker_main,
                       args=(w, groups[w], args, state_qs[w], ctrl_q,
                             recycle_lock, recycle_last),
                       daemon=True)
        p.start()
        procs.append(p)
    for q in state_qs:
        q.put({"update": 0, "state": _dumps(model.state_dict())})

    total_steps = base_steps
    run_steps = 0
    t_all = time.time()
    last_wall = 60.0
    for upd in range(1, args.updates + 1):
        t_upd = time.time()
        grace = (args.first_update_timeout if upd == 1
                 else args.update_timeout)
        deadline = t_upd + max(grace, 1.8 * last_wall)
        msgs = []
        while len(msgs) < args.workers:
            remain = deadline - time.time()
            if remain <= 0:
                break
            try:
                m = ctrl_q.get(timeout=remain)
            except Empty:
                break
            if m.get("update") != upd:
                p = m.get("path")
                if p:
                    try:
                        Path(p).unlink()
                    except OSError:
                        pass
                print("  [main] dropped stale rollout w%s upd=%s"
                      % (m.get("wid"), m.get("update")), flush=True)
                continue
            msgs.append(m)
        if len(msgs) < args.workers:
            print("  [main] partial round: %d/%d workers"
                  % (len(msgs), args.workers), flush=True)
        tg, tgl, ta, tlp, tadv, tret, tm = [], [], [], [], [], [], []
        eps, rets = [], []
        for m in msgs:
            if m["path"] is None:
                continue
            d = torch.load(m["path"])
            tg.append(d["g"])
            tgl.append(d["gl"])
            ta.append(d["a"])
            tlp.append(d["lp"])
            tadv.append(d["adv"])
            tret.append(d["ret"])
            tm.append(d["m"])
            try:
                Path(m["path"]).unlink()
            except OSError:
                pass
            eps.extend(m["eps"])
            rets.extend(m["rets"])
        if not ta:
            print("update %d: no samples" % upd, flush=True)
        else:
            tg = torch.cat(tg).to(dev)
            tgl = torch.cat(tgl).to(dev)
            ta = torch.cat(ta).to(dev)
            tlp = torch.cat(tlp).to(dev)
            tadv = torch.cat(tadv).to(dev)
            tret = torch.cat(tret).to(dev)
            tm = torch.cat(tm).to(dev)
            tadv = (tadv - tadv.mean()) / (tadv.std() + 1e-8)
            n = len(ta)
            pl = vl = el = kl = 0.0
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
                    if ref_model is not None:
                        with torch.no_grad():
                            ref_logits, _ = ref_model(tg[mb], tgl[mb])
                            ref_logits = ref_logits.masked_fill(
                                tm[mb] == 0, -1e9)
                            ref_dist = torch.distributions.Categorical(
                                logits=ref_logits)
                            kl = torch.distributions.kl_divergence(
                                ref_dist, dist).mean()
                    else:
                        kl = torch.zeros((), device=dev)
                    floor_pen = torch.relu(
                        torch.as_tensor(args.ent_floor, device=dev) - ent)
                    loss = (pi_loss + 0.5 * v_loss - args.ent_coef * ent +
                            args.kl_coef * kl +
                            args.ent_floor_coef * floor_pen)
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    pl, vl, el = float(pi_loss), float(v_loss), float(ent)
            total_steps += n
            run_steps += n
            sps = run_steps / (time.time() - t_all)
            mr = float(np.mean(rets)) if rets else float("nan")
            last_wall = time.time() - t_upd
            print("update %d/%d | wk=%d/%d steps=%d (%.1f/s across %d envs) "
                  "eps=%s ret_mean=%.2f | pi=%.3f v=%.3f ent=%.3f kl=%.3f"
                  % (upd, args.updates, len(msgs), args.workers,
                     total_steps, sps, len(args.instances),
                     ",".join(str(x) for x in eps), mr, pl, vl, el,
                     float(kl)),
                  flush=True)
            ckpt = RUN / ("ppo_%s%d.pt" % (args.tag, total_steps))
            torch.save({"upd": upd, "steps": total_steps,
                        "model": model.state_dict(), "args": vars(args)},
                       ckpt)
            print("saved", ckpt, flush=True)
        for q in state_qs:
            q.put({"update": upd, "state": _dumps(model.state_dict())})

    for q in state_qs:
        q.put({"stop": True})
    for p in procs:
        p.join(timeout=30)
    # Workers normally close their envs, but a crashed worker can leave its
    # game/tunnel behind. Sweep only the instances owned by this run.
    for name in args.instances:
        idx = int(name.replace("env", ""))
        gm = GameManager(game_dir=AI / "instances" / name,
                         ws_port=14521 + idx)
        try:
            gm.stop_game()
        except Exception:
            pass
        try:
            gm.stop_tunnel()
        except Exception:
            pass
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
