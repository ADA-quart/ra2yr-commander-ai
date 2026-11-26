"""Instance-count ladder bench for the RA2 farm.

Re-test protocol (2026-10-16, after the cnc-ddraw hide_window patch):

    for N in 12,16,24,32,64:
        kill leftovers -> launch ppo_train_multi with env0..envN-1
        -> wait for play to start, then measure PLAY_WINDOW seconds
        -> kill trainer + games, save metrics, cooldown, next rung

Per-rung metrics: episodes completed inside the window, sum of their
lengths (env-steps), env-steps/s, per-env episode counts (stuck check),
cumulative steps/s from the last "update" line.  One JSON per rung plus
bench_ladder.json at the end.

Run:  <ra2ai python> env\\bench_multi.py    (stdout -> bench_ladder.out.log)
"""
import json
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
INIT = RUN_DIR / "ppo_r2c_8192.pt"
RUNGS = [12, 16, 24, 32, 64]
PLAY_WINDOW = 20 * 60
MAX_LOAD_WAIT = 25 * 60
COOLDOWN = 60
POLL = 15.0

RE_UPD = re.compile(
    r"update (\d+)/\d+ \| steps=(\d+) \(([\d.]+)/s across (\d+) envs\) "
    r"eps=([\d,]*)")
RE_EP = re.compile(
    r"\[(env\d+)\] episode \d+: len=(\d+) ret=(-?[\d.]+) outcome=(\w+)")


def say(msg):
    print("[bench %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def run_rung(n):
    names = ["env%d" % i for i in range(n)]
    tag = "bench%d" % n
    logp = RUN_DIR / ("train_%s.out.log" % tag)
    kill_all_games()
    time.sleep(5)
    say("rung %d START (instances env0..env%d)" % (n, n - 1))
    with open(logp, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(
            [PY, "-u", "env\\ppo_train_multi.py", "--instances", *names,
             "--steps", "32", "--updates", "999", "--init", str(INIT),
             "--tag", tag + "_", "--init-wave", "4", "--init-wave-gap", "10"],
            cwd=str(AI), stdout=lf, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
    t0 = time.time()
    off = 0
    eps = []
    ups = []
    errs = 0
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
            errs += chunk.count("Traceback (most recent call last)")
            if eps and play_start is None:
                play_start = t
                say("rung %d: play started (%.1f min after launch)"
                    % (n, (t - t0) / 60.0))
            if play_start is not None:
                if t - play_start >= PLAY_WINDOW:
                    break
            elif t - t0 >= MAX_LOAD_WAIT:
                no_play = True
                break
            if proc.poll() is not None:
                crashed = True
                break
            if t - last_say >= 120:
                last_say = t
                say("rung %d: %.1f min, eps=%d ups=%d errs=%d"
                    % (n, (t - t0) / 60.0, len(eps), len(ups), errs))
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
        n=n, started=play_start is not None, no_play=no_play,
        crashed=crashed, wall_min=round((tend - t0) / 60.0, 1),
        win_min=round(wall / 60.0, 2), win_eps=len(win),
        win_ep_steps=win_steps,
        rate=round(win_steps / wall, 2) if wall > 0 else 0.0,
        avg_len=round(win_steps / len(win), 1) if win else 0.0,
        eps_total=len(eps), tracebacks=errs, per_env=per_env, stuck=stuck,
        last_update=(ups[-1] if ups else None))
    (RUN_DIR / ("bench_result_%d.json" % n)).write_text(
        json.dumps(res, indent=1), encoding="utf-8")
    say("rung %d DONE wall=%.1fm eps=%d steps=%d rate=%.2f/s avg_len=%.0f "
        "stuck=%s ups=%s"
        % (n, res["wall_min"], res["win_eps"], res["win_ep_steps"],
           res["rate"], res["avg_len"], stuck or "-",
           res["last_update"][1:] if res["last_update"] else "-"))
    time.sleep(COOLDOWN)
    return res


def main():
    out = []
    for n in RUNGS:
        out.append(run_rung(n))
    (RUN_DIR / "bench_ladder.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    say("ALL RUNGS DONE")
    for r in out:
        say("N=%s: rate=%.2f/s eps=%s avg_len=%.0f wall=%.0fm"
            % (r["n"], r["rate"], r["win_eps"], r["avg_len"], r["wall_min"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
