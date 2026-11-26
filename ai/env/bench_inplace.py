"""P3: in-place-restart throughput ladder + 12-route soak (2026-10-17).

Protocol (in-process restart era):
    for N in 12,16,24,32:
        kill leftovers -> ppo_train_multi --inplace (serve dll) env0..envN-1
        -> wait for play, measure PLAY_WINDOW -> kill, save metrics, cooldown
    then SOAK: 12 routes x 60 min (restart-fatigue check)

Metrics: window env-steps/s, episodes, avg length, per-env counts,
in-place restarts (+avg seconds), fallbacks, tracebacks, stuck envs.
Output: bench_inplace_result_N.json, bench_inplace_soak.json,
        bench_inplace_ladder.json

Run:  <ra2ai python> env\\bench_inplace.py   (stdout -> bench_inplace.out.log)
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

AI = Path(r"C:\Projects\hsjj\ai")
sys.path.insert(0, str(AI))
from env.game_manager import kill_all_games  # noqa: E402

PY = r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe"
RUN_DIR = AI / "runs" / "native_ppo"
RUNGS = [int(x) for x in os.environ.get("BENCH_RUNGS",
                                        "12,16,24,32").split(",") if x.strip()]
DO_SOAK = os.environ.get("BENCH_SOAK", "1").strip() == "1"
TAG = os.environ.get("BENCH_TAG", "").strip()
PLAY_WINDOW = 12 * 60
MAX_LOAD_WAIT = 18 * 60
COOLDOWN = 60
POLL = 15.0
SOAK_N = 12
SOAK_WINDOW = 60 * 60

RE_UPD = re.compile(
    r"update (\d+)/\d+ \| steps=(\d+) \(([\d.]+)/s across (\d+) envs\) "
    r"eps=([\d,]*)")
RE_EP = re.compile(
    r"\[(env\d+)\] episode \d+: len=(\d+) ret=(-?[\d.]+) outcome=(\w+)")
RE_IP = re.compile(r"\[inplace\] restart ok in ([\d.]+)s")
RE_IPF = re.compile(r"inplace reset failed")


def say(msg):
    print("[bench %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def run_stage(n, window, tag, soak=False):
    names = ["env%d" % i for i in range(n)]
    logp = RUN_DIR / ("train_%s.out.log" % tag)
    kill_all_games()
    time.sleep(5)
    say("%s START (env0..env%d, window %.0f min)"
        % (tag, n - 1, window / 60.0))
    env = dict(os.environ, RA2YRCPP_POC_SAVELOAD="serve")
    with open(logp, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(
            [PY, "-u", "env\\ppo_train_multi.py", "--instances", *names,
             "--steps", "32", "--updates", "999",
             "--episode-max", "300", "--inplace",
             "--tag", tag + "_", "--init-wave", "4", "--init-wave-gap", "10"],
            cwd=str(AI), stdout=lf, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW, env=env)
    t0 = time.time()
    off = 0
    eps, ups, ips = [], [], []
    errs = 0
    ipf = 0
    play_start = None
    no_play = False
    crashed = False
    last_say = 0.0
    try:
        while True:
            time.sleep(POLL)
            try:
                with open(logp, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(off)
                    chunk = f.read()
                    off = f.tell()
            except OSError:
                chunk = ""
            t = time.time()
            for m in RE_EP.finditer(chunk):
                eps.append((t, m.group(1), int(m.group(2))))
            for m in RE_UPD.finditer(chunk):
                ups.append((t, int(m.group(2)), float(m.group(3)),
                            int(m.group(4))))
            for m in RE_IP.finditer(chunk):
                ips.append((t, float(m.group(1))))
            errs += chunk.count("Traceback (most recent call last)")
            ipf += len(RE_IPF.findall(chunk))
            if eps and play_start is None:
                play_start = t
                say("%s: play started (%.1f min after launch)"
                    % (tag, (t - t0) / 60.0))
            if play_start is not None:
                if t - play_start >= window:
                    break
            elif t - t0 >= MAX_LOAD_WAIT:
                no_play = True
                break
            if proc.poll() is not None:
                crashed = True
                break
            if t - last_say >= 300:
                last_say = t
                say("%s: %.1f min, eps=%d ups=%d restarts=%d errs=%d"
                    % (tag, (t - t0) / 60.0, len(eps), len(ups), len(ips),
                       errs))
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=20)
        except Exception:
            pass
        kill_all_games()
    tend = time.time()
    win = [e for e in eps if play_start is not None and e[0] >= play_start]
    win_steps = sum(e[2] for e in win)
    wall = (tend - play_start) if play_start is not None else 0.0
    per_env = {}
    for e in eps:
        per_env[e[1]] = per_env.get(e[1], 0) + 1
    stuck = [k for k in names if per_env.get(k, 0) == 0]
    res = dict(
        n=n, soak=soak, started=play_start is not None, no_play=no_play,
        crashed=crashed, wall_min=round((tend - t0) / 60.0, 1),
        win_min=round(wall / 60.0, 2), win_eps=len(win),
        win_ep_steps=win_steps,
        rate=round(win_steps / wall, 2) if wall > 0 else 0.0,
        avg_len=round(win_steps / len(win), 1) if win else 0.0,
        restarts=len(ips),
        restart_avg_s=(round(sum(s for _, s in ips) / len(ips), 1)
                       if ips else None),
        fallbacks=ipf, eps_total=len(eps), tracebacks=errs,
        per_env=per_env, stuck=stuck,
        last_update=(ups[-1] if ups else None))
    suffix = ("_" + TAG) if TAG else ""
    out = RUN_DIR / ((("bench_inplace_soak%s.json" % suffix) if soak
                      else ("bench_inplace_result_%d%s.json" % (n, suffix))))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say("%s DONE wall=%.1fm eps=%d steps=%d rate=%.2f/s avg_len=%.0f "
        "restarts=%d(%s avg) fallbacks=%d stuck=%s"
        % (tag, res["wall_min"], res["win_eps"], res["win_ep_steps"],
           res["rate"], res["avg_len"], res["restarts"],
           res["restart_avg_s"] if res["restart_avg_s"] is not None else "-",
           res["fallbacks"], stuck or "-"))
    time.sleep(COOLDOWN)
    return res


def main():
    out = []
    for n in RUNGS:
        out.append(run_stage(n, PLAY_WINDOW, "bench%d%s" % (n, TAG)))
    soak = None
    if DO_SOAK:
        soak = run_stage(SOAK_N, SOAK_WINDOW, "soak12%s" % TAG, soak=True)
    _suffix = ("_" + TAG) if TAG else ""
    (RUN_DIR / ("bench_inplace_ladder%s.json" % _suffix)).write_text(
        json.dumps({"sweep": out, "soak": soak}, indent=1), encoding="utf-8")
    say("ALL STAGES DONE")
    for r in out:
        say("N=%s: rate=%.2f/s eps=%s avg_len=%.0f restarts=%d fallbacks=%d "
            "wall=%.0fm"
            % (r["n"], r["rate"], r["win_eps"], r["avg_len"],
               r["restarts"], r["fallbacks"], r["wall_min"]))
    if soak is not None:
        say("SOAK12: rate=%.2f/s eps=%d restarts=%d fallbacks=%d "
            "tracebacks=%d wall=%.0fm"
            % (soak["rate"], soak["win_eps"], soak["restarts"],
               soak["fallbacks"], soak["tracebacks"], soak["wall_min"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
