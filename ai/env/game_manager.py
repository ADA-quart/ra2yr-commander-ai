"""Game lifecycle manager for RA2 RL training.

Responsibilities:
  * start the local CnCNet tunnel (UDP 50000) once
  * start / stop the patched spawner (gamemd-spawn-ra2yrcpp.exe -SPAWN ...)
  * wait until the match is actually running (frame advancing, stage=INGAME)
  * restart a fresh match (destroy + relaunch + wait)

The game reads spawn.ini from its own directory, so the match configuration
(map, players, in-game AI, credits, speed) is controlled by rewriting that file
via make_spawn_ini.py.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

GAME_DIR = Path(r"C:\Projects\hsjj\ai\game_ai1")
AI_DIR = Path(r"C:\Projects\hsjj\ai")
PYTHON = Path(r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe")
LOG_DIR = AI_DIR / "logs"

GAME_EXE = "gamemd-spawn-ra2yrcpp.exe"
BRIDGE_DLL = "libra2yrcpp.dll"
TUNNEL_PORT = 50000
WS_PORT = 14521


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bridge_dll_stale(game_dir: Path) -> Optional[str]:
    """Describe how this instance's bridge differs from the master build.

    The farm copies are independent files, so an instance can silently keep an
    old build; on 2026-10-21 env127 still held the 10-19 DLL, whose class
    parser never wrote the ``deployed`` bit, and five negative probes on it
    came close to being recorded as "deployment is unsupported".
    """
    inst = Path(game_dir) / BRIDGE_DLL
    master = GAME_DIR / BRIDGE_DLL
    if not inst.exists() or not master.exists():
        return None
    inst_md5 = _md5(inst)
    master_md5 = _md5(master)
    if inst_md5 == master_md5:
        return None
    return ("%s md5=%s != master %s md5=%s (copy: cp -f '%s' '%s')"
            % (inst, inst_md5[:12], master, master_md5[:12], master, inst))


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, errors="replace")


def process_running(name: str) -> bool:
    out = _run(["tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH"]).stdout
    return name.lower() in out.lower()


def kill(name: str) -> None:
    _run(["taskkill", "/F", "/IM", name])


def kill_by_dir(game_dir: Path) -> None:
    """Kill only the game processes whose exe lives in `game_dir`.

    Parallel training runs one instance per directory; a global taskkill would
    also kill every sibling instance.
    """
    # Fast path: psutil (wmic is removed on newer Windows builds, which made
    # this silently fail and left games running after env.close()).
    try:
        import psutil  # type: ignore
        target = str(game_dir).lower()
        killed = []
        for p in psutil.process_iter(["pid", "exe"]):
            try:
                exe = (p.info.get("exe") or "").lower()
            except Exception:
                continue
            if "gamemd" in exe and target in exe:
                try:
                    p.kill()
                    killed.append(p)
                except Exception:
                    pass
        if killed:
            try:
                psutil.wait_procs(killed, timeout=5.0)
            except Exception:
                pass
            # A second pass catches a process that appeared while the first
            # scan was in progress.
            for p in psutil.process_iter(["pid", "exe"]):
                try:
                    exe = (p.info.get("exe") or "").lower()
                    if "gamemd" in exe and target in exe:
                        p.kill()
                        p.wait(timeout=3.0)
                except Exception:
                    pass
        return
    except ImportError:
        pass
    try:
        out = _run(["wmic", "process", "where",
                    "name='gamemd-spawn-ra2yrcpp.exe'", "get",
                    "ProcessId,ExecutablePath"]).stdout
    except Exception:
        return
    target = str(game_dir).lower()
    for line in out.splitlines():
        if target not in line.lower():
            continue
        parts = line.split()
        if parts and parts[-1].isdigit():
            _run(["taskkill", "/F", "/PID", parts[-1]])
    time.sleep(2.0)


class GameManager:
    def __init__(self, game_dir: Path = GAME_DIR, ws_port: int = WS_PORT):
        self.game_dir = Path(game_dir)
        self.ws_port = ws_port
        self.tunnel_proc: Optional[subprocess.Popen] = None
        self.tunnel_port = self._read_tunnel_port()

    def _read_tunnel_port(self) -> int:
        """Per-instance tunnel port: the Port= inside the [Tunnel] section.

        spawn.ini contains several Port= keys ([Settings] has the player UDP
        port), so a naive "first Port=" scan picks the wrong one.
        """
        sp = self.game_dir / "spawn.ini"
        try:
            import re
            text = sp.read_text(encoding="latin-1")
            m = re.search(r"\[Tunnel\][^\[]*?Port\s*=\s*(\d+)", text,
                          re.IGNORECASE | re.DOTALL)
            if m:
                return int(m.group(1))
        except Exception:
            pass
        return TUNNEL_PORT

    # ---------------- tunnel ----------------
    def ensure_tunnel(self) -> None:
        """Start this instance's UDP tunnel if it is not already listening.

        Every instance needs its own tunnel: the relay keys clients by the
        sender slot id (0..7) in the UDP header, so four instances all using
        slot 0 would overwrite each other's address in a shared tunnel.
        """
        out = _run(["netstat", "-ano"]).stdout
        if f":{self.tunnel_port}" in out:
            return
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.tunnel_proc = subprocess.Popen(
            [str(PYTHON), "-m", "pycncnettunnel.main", "--ip", "0.0.0.0",
             "--port", str(self.tunnel_port)],
            stdout=open(LOG_DIR / f"tunnel-{self.tunnel_port}.out.log", "a"),
            stderr=open(LOG_DIR / f"tunnel-{self.tunnel_port}.err.log", "a"),
            cwd=str(AI_DIR),
        )
        time.sleep(2.0)

    def stop_tunnel(self) -> None:
        """Stop this instance's tunnel, including one inherited from a prior run."""
        proc = self.tunnel_proc
        try:
            import psutil  # type: ignore
            found = []
            port_arg = str(self.tunnel_port)
            for p in psutil.process_iter(["pid", "cmdline"]):
                try:
                    cmd = p.info.get("cmdline") or []
                except Exception:
                    continue
                if "pycncnettunnel.main" in cmd and \
                        ("--port" in cmd and
                         port_arg in cmd):
                    found.append(p)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            for p in found:
                try:
                    p.terminate()
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            if found:
                psutil.wait_procs(found, timeout=3.0)
                for p in found:
                    try:
                        if p.is_running():
                            p.kill()
                    except Exception:
                        pass
        except ImportError:
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        self.tunnel_proc = None

    # ---------------- game ----------------
    def is_game_running(self) -> bool:
        """True when a game process from THIS instance directory is alive.

        Must be per-directory: with parallel instances a global name check
        makes every instance believe some (sibling's) game is already
        running, so it skips launching its own - env1 never spawned while
        env0 was up and the client hammered a dead port 14522
        (multi-instance smoke test, 2026-10-16).
        """
        target = str(self.game_dir).lower()
        try:
            import psutil  # type: ignore
            for p in psutil.process_iter(["exe"]):
                try:
                    exe = (p.info.get("exe") or "").lower()
                except Exception:
                    continue
                if "gamemd" in exe and target in exe:
                    return True
            return False
        except ImportError:
            pass
        out = _run(["wmic", "process", "get", "ExecutablePath"]).stdout
        return "gamemd" in out.lower() and target in out.lower()

    def start_game(self, wait: bool = True, timeout: float = 90.0) -> bool:
        """Launch the spawner; it reads spawn.ini and jumps straight into a match."""
        stale = bridge_dll_stale(self.game_dir)
        if stale:
            print("BRIDGE_DLL_STALE %s" % stale, flush=True)
        self.ensure_tunnel()
        kill_by_dir(self.game_dir)
        subprocess.Popen(
            [str(self.game_dir / GAME_EXE), "-SPAWN", "-CD", "-LOG"],
            cwd=str(self.game_dir),
                startupinfo=game_startupinfo(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait:
            return True
        return wait_for_match(timeout=timeout, ws_port=self.ws_port)

    def wait_for_match(self, timeout: float = 90.0) -> bool:
        """Block until the game reports an advancing in-game frame counter."""
        return wait_for_match(timeout=timeout, ws_port=self.ws_port)

    def stop_game(self) -> None:
        kill_by_dir(self.game_dir)
        # Do not let RA2Env launch the replacement while the old process is
        # still releasing its WebSocket port.
        for _ in range(20):
            if not self.is_game_running():
                return
            time.sleep(0.25)

    def new_match(self, spawn_ini_args: Optional[list[str]] = None) -> bool:
        """Regenerate spawn.ini (optional) and start a brand new match."""
        if spawn_ini_args is not None:
            subprocess.run([str(PYTHON), str(AI_DIR / "make_spawn_ini.py"),
                            *spawn_ini_args], cwd=str(AI_DIR),
                           capture_output=True, text=True)
        return self.start_game(wait=True)


def kill_all_games() -> None:
    for name in (GAME_EXE, "gamemd-spawn.exe", "gamemd.exe", "Syringe.exe"):
        kill(name)
    time.sleep(1.0)


async def wait_for_match_async(timeout: float = 90.0, ws_port: int = WS_PORT,
                               manager=None) -> bool:
    """Wait until a match is running and its frame counter is advancing.

    If `manager` (a started pyra2yr Manager) is given it is reused, so a
    training loop can keep one connection alive across matches.
    """
    from pyra2yr.manager import Manager

    own = manager is None
    M = manager
    if own:
        M = Manager(address="127.0.0.1", port=ws_port)
        M.poll_frequency = 5
        M.start()
    try:
        # Accept only an ADVANCING state: a manager that was kept across a
        # game-process restart can still hold the previous match's final
        # state ("INGAME, frame 8000, defeated") - frozen, because the ws
        # client is dead and never reconnects.  Waiting for the frame
        # counter to move filters those out (2026-10-16 multi-run "instant
        # loss spiral": every reset re-read the stale defeated state and
        # produced 1-9 step "loss" episodes).  The extra ~0.3-0.5 s is
        # negligible for the MCV-deploy timing.
        deadline = time.time() + timeout
        last = None
        last_t = time.time()
        while time.time() < deadline:
            s = M.state.s
            if s is not None and s.current_frame > 0 and len(s.houses) > 0:
                f = s.current_frame
                if last is None:
                    last, last_t = f, time.time()
                elif f != last:
                    return True          # live match, frame counter moving
                elif time.time() - last_t > 8.0:
                    return False         # frozen in-game state -> stale
            await asyncio.sleep(0.25)
        return False
    finally:
        if own and M is not None:
            try:
                await asyncio.wait_for(M.stop(), timeout=3)
            except Exception:
                pass


_HIDDEN_DESKTOP_HANDLE = None


def game_startupinfo():
    """Kept for callers that want the policy in one place."""
    return hidden_desktop_startupinfo()


def hidden_desktop_startupinfo(desktop: str = "RA2Farm"):
    """STARTUPINFO that launches the child on an invisible Windows desktop.

    The game re-shows/recenters its window during loading, so hiding it
    after creation always left a short flash on the user's screen.
    Launching on a hidden desktop removes it from the interactive desktop
    entirely (validated 2026-10-16: a live game ran at 63 fps for 100 s
    with zero visible windows on the user desktop).
    ``RA2_SHOW_GAME=1`` returns ``None`` so the child inherits the caller's
    (interactive) desktop and its window is visible; batches never set it.
    """
    if os.environ.get("RA2_SHOW_GAME", "0") not in ("", "0"):
        return None
    import ctypes
    global _HIDDEN_DESKTOP_HANDLE
    if _HIDDEN_DESKTOP_HANDLE is None:
        _HIDDEN_DESKTOP_HANDLE = ctypes.windll.user32.CreateDesktopW(
            desktop, None, None, 0, 0x000F01FF, None)
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0  # SW_HIDE
    si.lpDesktop = desktop
    return si


def move_window_offscreen(pid: int, timeout: float = 30.0) -> bool:
    """Hide the game window of `pid` (and move it off-screen) once it exists.

    "Headless" mode for the farm: the game re-centers its window on every
    load phase, so moving alone is a tug-of-war (the window keeps flashing
    on the desktop).  SW_HIDE sticks - the game's SetWindowPos re-centers a
    hidden window but never re-shows it.  Rendering/logic keeps running;
    the desktop stays clean.
    """
    import ctypes
    import time
    from ctypes import wintypes

    u32 = ctypes.windll.user32
    SWP = 0x0001 | 0x0004 | 0x0010  # NOSIZE | NOZORDER | NOACTIVATE

    def find_hwnd():
        found = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, _):
            wpid = wintypes.DWORD()
            u32.GetWindowThreadProcessId(hwnd, ctypes.byref(wpid))
            if wpid.value == pid and u32.IsWindowVisible(hwnd):
                found.append(hwnd)
            return True

        u32.EnumWindows(cb, 0)
        return found[0] if found else None

    deadline = time.time() + timeout
    while time.time() < deadline:
        hwnd = find_hwnd()
        if hwnd:
            u32.ShowWindow(hwnd, 0)  # SW_HIDE
            u32.SetWindowPos(hwnd, 0, -32000, -32000, 0, 0, SWP)
            return True
        time.sleep(0.5)
    return False


def wait_for_match(timeout: float = 90.0, ws_port: int = WS_PORT) -> bool:
    import asyncio as _a
    return _a.run(wait_for_match_async(timeout=timeout, ws_port=ws_port))


async def restart_in_place_async(gm, manager, frame_before: int,
                                 done_timeout: float | None = None,
                                 resume_timeout: float | None = None,
                                 nonce: str | None = None,
                                 resume_check=None) -> float:
    """In-process match restart via restart_req / restart_done sentinels.

    Requires a serve-mode libra2yrcpp.dll (RA2YRCPP_POC_SAVELOAD=serve).
    Returns seconds from the request write until the new match streams.
    Raises on timeout so callers can fall back to a process restart.
    """
    if done_timeout is None:
        done_timeout = float(os.getenv("RA2YRCPP_RESTART_DONE_TIMEOUT",
                                      "15"))
    if resume_timeout is None:
        resume_timeout = float(os.getenv("RA2YRCPP_RESTART_RESUME_TIMEOUT",
                                        "45"))
    inst = gm.game_dir
    req = inst / "restart_req"
    req_tmp = inst / "restart_req.tmp"
    done = inst / "restart_done"
    if nonce is None:
        nonce = "ip%d" % int(time.time() * 1000)
        req_tmp.write_text(nonce + "\n")
        os.replace(req_tmp, req)
    t0 = time.time()
    while time.time() - t0 < done_timeout:
        try:
            if done.exists() and nonce in done.read_text(errors="replace"):
                break
        except OSError:
            pass
        await asyncio.sleep(0.5)
    else:
        # Leave no stale sentinel behind: the next game process would pick
        # it up and replay it as a spurious restart (observed: consume gaps
        # of 60-80 s after a give-up).
        try:
            req.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(
            "restart_done timeout after %.1fs (nonce=%s; dll missed request)"
            % (done_timeout, nonce))
    while time.time() - t0 < done_timeout + resume_timeout:
        s = manager.state.s
        if s is not None:
            if resume_check is not None:
                if resume_check(s):
                    return time.time() - t0
            elif s.current_frame < frame_before:
                f1 = s.current_frame
                await asyncio.sleep(2.0)
                s2 = manager.state.s
                if s2 is not None and s2.current_frame > f1:
                    return time.time() - t0
        await asyncio.sleep(1.0)
    raise RuntimeError("state stream did not resume after inplace restart")


async def wait_for_fast_restart_async(fs, restart_baseline: int,
                                      timeout: float | None = None) -> float:
    """Wait for an automatic DLL restart using the fast-state generation.

    The defeat path is owned by the game thread: it publishes a terminal
    generation, calls the in-place restart itself, and increments
    ``restart_seq`` when the restart call returns.  Python may have been
    blocked in a command round-trip during the defeat, so the terminal event
    must be observed from the shared-memory header rather than inferred from
    the old match's protobuf state.
    """
    if timeout is None:
        timeout = float(os.getenv("RA2YRCPP_AUTO_RESTART_TIMEOUT", "20"))
    t0 = time.time()
    while time.time() - t0 < timeout:
        meta = fs.meta()
        if (meta is not None
                and int(meta["restart_seq"]) > int(restart_baseline)
                and not int(meta.get("restart_pending", 0))):
            snap = fs.read()
            if snap is not None and int(snap["frame"]) > 0:
                hs = snap["houses"]
                me_flags = None
                for i in range(len(hs)):
                    row_flags = int(hs[i][4])
                    if row_flags & 2:
                        me_flags = row_flags
                        break
                if me_flags is None or not (me_flags & 1):
                    return time.time() - t0
        await asyncio.sleep(0.05)
    raise RuntimeError(
        "automatic in-place restart timeout after %.1fs (restart_seq %s)"
        % (timeout, restart_baseline))


if __name__ == "__main__":
    # smoke test: start a fresh match and report
    gm = GameManager()
    print("tunnel ...")
    gm.ensure_tunnel()
    print("starting match ...")
    ok = gm.new_match(["--players", "1", "--ai", "1"])
    print("match started:", ok, "running:", gm.is_game_running())
