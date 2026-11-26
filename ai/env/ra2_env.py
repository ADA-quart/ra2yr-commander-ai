"""RA2Env - a Gymnasium-compatible environment around a live Yuri's Revenge match.

Bridges the async pyra2yr client into a synchronous Gym API by running one
asyncio event loop in a background thread, and the whole match lifecycle
(launch / play / restart) through GameManager.

Observation  : Dict{grid: Box(9,64,64) float32, global: Box(12,) float32}
Action       : Discrete(12)  (see actions.py)
Reward       : outcome(sparse) + combat + economy  (see _reward())
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from typing import Any, Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:                                   # pragma: no cover
    gym = None
    spaces = None

from .build_planner import next_step as plan_next
from .actions import Action, ActionExecutor, N_ACTIONS
from .game_manager import GameManager
from .observation import (GLOBAL_DIM, GRID_CHANNELS, GRID_SIZE,
                          ObservationEncoder, encode_fast)
from .faststate import FastState
from . import ra2_types as T

# Wall-clock seconds advanced per env step. With GameSpeed=1 the engine runs at
# ~60 frames/s, so 0.5s == ~30 frames: long enough for most orders to actually
# take effect (buildings, unit movement) without stalling the rollout.
STEP_SECONDS = 0.5
IDLE_MONEY_FLOOR = 30000.0
IDLE_PENALTY_SCALE = 0.002
IDLE_PENALTY_CAP = 0.02
REWARD_COMBAT_SCALE = float(
    os.environ.get("RA2_REWARD_COMBAT_SCALE", "0.25"))
REWARD_OWN_LOSS_WEIGHT = float(
    os.environ.get("RA2_REWARD_OWN_LOSS_WEIGHT", "1.0"))
REWARD_WIN = float(os.environ.get("RA2_REWARD_WIN", "10"))
REWARD_LOSS = float(os.environ.get("RA2_REWARD_LOSS", "-10"))
REWARD_BUILD_BONUS = float(os.environ.get("RA2_REWARD_BUILD_BONUS", "0.10"))
_PROCESS_RECYCLE_LOCK = threading.Lock()
_PROCESS_RECYCLE_LAST = 0.0


def _supervise_manager(M: Any) -> None:
    """Run pyra2yr's state pump so one malformed bridge reply cannot kill it.

    ``Manager.get_state`` raises RuntimeError when the result that arrives under
    its own request id carries a different command's payload - seen live as
    ``failed to unpack state: command_id: 243 result { type_url:
    "type.googleapis.com/ra2yrproto.commands.UnitOrder" }`` - and ``mainloop``
    only catches TimeoutError around the fetch, so the exception ends the task
    (2-4 times per log, i.e. once per episode).  From that moment ``M.state.s``
    is the snapshot taken at the moment of death: fix6 (2026-10-22) spent a
    whole batch issuing placements that the bridge answered with code 0 for a
    building that had been placed long before, while ``DAGGER_DEF bld=`` never
    left the opening's 5.
    """
    from ra2yrproto import commands_yr

    async def get_state():
        cmd = commands_yr.GetGameState()
        try:
            res = await M.client.exec_command(cmd,
                                               timeout=M.fetch_state_timeout)
        except asyncio.exceptions.TimeoutError:
            return None
        if not res.result.Unpack(cmd):
            M.pump_bad_replies = getattr(M, "pump_bad_replies", 0) + 1
            return None
        return cmd.state

    async def pump(coro_factory, label, alive=None):
        while not M._stop.is_set():
            try:
                await coro_factory()
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:               # noqa: BLE001
                if alive is not None and not alive():
                    return
                n = getattr(M, "pump_restarts", 0) + 1
                M.pump_restarts = n
                print("RA2_STATE_PUMP %s restart #%d after %s: %s"
                      % (label, n, type(exc).__name__, str(exc)[:120]),
                      flush=True)
                await asyncio.sleep(1.0)

    M.get_state = get_state
    # Manager.start() opens both sockets and spawns the two loops; connect() is
    # the socket half, so take the loops over instead of running them twice.
    M.client.connect()
    M._main_task = asyncio.ensure_future(pump(M.mainloop, "mainloop"))
    # A poll socket that closed leaves WebSocketClient.in_queue None, so
    # restarting that loop would only spin on a dead connection; the env
    # rebuilds the whole manager in that case.
    poll_conn = M.client.conns["poll"]
    M.client._poll_task = asyncio.ensure_future(
        pump(M.client._poll_loop, "poll",
             alive=lambda: poll_conn.in_queue is not None))


def _idle_penalty(money: float) -> float:
    """Small pressure to spend excess cash without swamping combat reward.

    Basic starts at 20k credits, so the old 8k floor applied a negative
    per-step penalty for the entire episode. Over a 1500-step match that
    constant dominated terminal rewards and value targets.
    """
    excess = max(0.0, float(money) - IDLE_MONEY_FLOOR)
    return min(
        IDLE_PENALTY_CAP,
        IDLE_PENALTY_SCALE * excess / 10000.0,
    )

# Scripted opening (see docs/tech-tree.md). PPO cannot discover this sequence
# on its own: it is a long-horizon dependency (~60 steps) where every wrong
# first move leads to an immediate loss, so the gradient points nowhere.
# The environment therefore drives the opening itself and hands control to the
# policy once the war factory exists - the policy still gets its own military
# actions at every step, which is also how "multi-tasking" works here: the
# build queue runs in parallel with whatever the army is ordered to do.
OPENING_ORDER = [
    # Order follows the sources collected in docs/game-rules.md section 4:
    #   Steam skirmish guide : power -> refinery -> barracks -> walls -> radar -> war factory
    #   CNCNZ top tactics    : power -> barracks -> dog -> refinery -> war factory,
    #                          then miner, tank, two miners, keep building tanks
    # (label, name pattern, how many we want)
    ("power",       r"Allied\s+Power\s+Plant|Soviet\s+Tesla\s+Reactor|Yuri\s+Bio\s+Reactor", 1),
    ("refinery",    r"Ore\s+Refinery", 1),
    ("barracks",    r"Barracks", 1),
    # NOTE: no "wall" goal here. Walls (r"\bWall\b" -> "Allied Wall" = the
    # GAWALL wall object) must NOT go through start_production(): the engine
    # validates with HouseClass::CanBuild which only accepts TechnoTypes, and
    # the wall object is far too small - the read went out of bounds and
    # crashed at 0x4F78C8 (2026-10-16). Walls need the overlay-placement
    # path (TODO, see STATUS.md).
    ("war_factory", r"War\s+Factory", 1),
    ("power-2",     r"Allied\s+Power\s+Plant|Soviet\s+Tesla\s+Reactor|Yuri\s+Bio\s+Reactor", 2),
    ("radar",       r"Airforce\s+Command|Radar\s+Tower|Psychic\s+Sensor", 1),
    ("defense-1",   r"Pill\s+Box|Sentry\s+Gun|Gattling\s+Cannon", 2),   # ground defense
    ("defense-2",   r"Patriot\s+Missile|Flak\s+Cannon|Gattling\s+Cannon", 2),  # anti-air
    ("service",     r"Service\s+Depot", 1),
    ("battle_lab",  r"Battle\s+Lab", 1),                                  # unlocks T3 units
]

# Units the script keeps producing once the base is up (see docs/game-rules.md
# section 4: "持续爆兵：坦克 + 步兵成编队").
PRODUCE_PATTERNS = {
    # CNCNZ: "build a miner, then a tank, then two miners, then keep building
    # tanks. Do not stop building units."
    "infantry": r"G\.?I\.?$|Conscript|Initiate",
    "miner":    r"Chrono\s+Miner|War\s+Miner",
    "vehicle":  r"Grizzly|Rhino|Lasher",
}

# Production rhythm: keep infantry and vehicles flowing together. The old
# cycle omitted infantry entirely after the war factory appeared, so the army
# became tanks-only even though the barracks was idle.
PRODUCE_CYCLE = ["infantry", "miner", "vehicle", "infantry",
                 "vehicle", "infantry", "miner", "vehicle"]

# Opening liveness.  r27a env5 (2026-10-24) spent 2000 steps on
# "waiting for placement ..." with ``_place_attempts={}``: a stranded own
# *infantry* in limbo satisfied the old pending test, and ``place_pending``
# only places buildings, so nothing could ever clear it.  The same run then
# lost its con-yard and logged ``deploy_mcv: RuntimeError`` from step 725 to
# the end of the budget -- no teacher step, no verdict, one arm void.
#
# ``_advance_opening`` runs every 4 env steps, so this tolerance is ~32 steps.
OPENING_DEAD_STREAK = 8


def opening_blocked(objects, me) -> bool:
    """True only when one of OUR *buildings* waits for a place click."""
    try:
        for o in objects:
            if not int(getattr(o, "in_limbo", 0)):
                continue
            if int(getattr(o, "on_map", 0)):
                continue
            if int(o.pointer_house) != int(me.self):
                continue
            if T.is_building(o):
                return True
    except Exception:                                  # noqa: BLE001
        return False
    return False


def opening_dead(streak: int, limit: int = OPENING_DEAD_STREAK) -> bool:
    """No con-yard and no MCV for long enough that the opening cannot recover."""
    return int(streak) >= int(limit)


# What the scripted opening aims for, in human build-order terms. The planner
# expands each goal into its real prerequisite chain, so this list does NOT
# need to mention barracks/war-factory explicitly.
BUILD_GOALS = [
    # Build-order prior from the install's AI pack (env/builtin_ai.py,
    # Extreme AI.ini [AI]), hand-trimmed for match pacing rather than mirrored:
    # power -> refinery -> barracks -> war factory -> defense.
    #
    # Kept deliberately SHORT: with the full 8-building list the script spends
    # several minutes on structures before anything else happens, which reads
    # as "the AI never builds units or defenses". Once these four exist the
    # army loop (units + defense structures) runs concurrently.
    # Order tuned so the army starts existing as early as possible:
    # power -> barracks (infantry) -> refinery (income) -> war factory
    # (vehicles/miners) -> defense. Building a pill box before the war factory
    # delayed armor and left the base with infantry only.
    "Power Plant", "Tesla Reactor", "Bio Reactor",
    "Barracks",
    "Ore Refinery",
    "War Factory",
    "Pill Box", "Sentry Gun", "Gattling Cannon",
]


class RA2Env(gym.Env if gym else object):
    metadata = {"render_modes": []}

    def __init__(self, port: int = 14521, max_steps: int = 1500,
                 game_dir: Optional[str] = None,
                 spawn_args: Optional[list[str]] = None,
                 regenerate_spawn: bool = False,
                 auto_launch: bool = True,
                 inplace_restart: bool = False,
                 frame_skip: Optional[int] = None,
                 poll_frequency: int = 10,
                 move_cooldown: int = 4) -> None:
        if gym is None:
            raise RuntimeError("gymnasium is required: pip install gymnasium")
        self.port = port
        self.max_steps = max_steps
        self.game_dir = (__import__("pathlib").Path(game_dir)
                         if game_dir else None)
        # Richer opening than a real match: the agent needs enough units and
        # money to survive long enough to learn something.
        self.spawn_args = spawn_args or ["--players", "1", "--ai", "1",
                                         "--units", "8", "--credits", "20000"]
        # In parallel training every instance directory already has its own
        # spawn.ini (written by make_instances.py) - regenerating it from here
        # would target the wrong directory.
        self.regenerate_spawn = regenerate_spawn
        self.auto_launch = auto_launch
        self.inplace_restart = inplace_restart
        # Modern farm mode: advance exactly `frame_skip` engine frames per
        # decision (at GameSpeed=0 the engine runs ~650 fps, so frame_skip=10
        # gives ~65 decisions/s per instance). None = legacy wall-clock mode.
        self.frame_skip = frame_skip
        # State polling rate (Hz): caps how often we can observe new frames.
        # Each poll costs the game a full state serialization, so this is a
        # trade-off knob between decision rate and engine speed.
        self.poll_frequency = poll_frequency
        # Minimum steps between two move-type orders (attack/defend/scout/
        # hold): every order re-runs pathing for the whole army, which is what
        # dragged the engine from 650 to ~50 fps.
        self.move_cooldown = move_cooldown

        self.observation_space = spaces.Dict({
            "grid": spaces.Box(0.0, 1.0, (GRID_CHANNELS, GRID_SIZE, GRID_SIZE), np.float32),
            "global": spaces.Box(-20.0, 20.0, (GLOBAL_DIM + 2,), np.float32),
        })
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.encoder = ObservationEncoder()
        self.executor: Optional[ActionExecutor] = None
        self.steps = 0
        self.episode_reward = 0.0
        self._cached_mask = None
        self._prev_value: Optional[tuple[float, float]] = None
        self._prev_bld = 0.0
        self.step_times: list[float] = []      # profiling
        self.opening_done = False              # scripted opening finished?
        self.opening_dead = False              # cannot recover: abort episode
        self._open_dead_streak = 0
        self.build_goals = list(BUILD_GOALS)
        self._openlabel_fails: dict[str, int] = {}
        self._last_move_action = None
        self._last_move_step = -99
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._rebuild_pending = False
        self._pending_restart_nonce = None
        # Fast-state generation fields.  The DLL publishes a terminal edge
        # before it restarts; Python must not infer the loss from a snapshot
        # that may already belong to the next match.
        self._seen_terminal_seq = 0
        self._restart_epoch_seen = 0
        self._auto_restart_pending = False
        self._auto_restart_baseline = 0
        self.inplace_restart_limit = max(
            1, int(os.environ.get("RA2YRCPP_INPLACE_LIMIT", "4")))
        self._inplace_since_process = 0
        self.last_restart_kind = "initial"
        self.process_recycle_lock = _PROCESS_RECYCLE_LOCK
        self.process_recycle_worker_lock = None
        self.process_recycle_last = None
        self.process_recycle_gap = max(
            0.0, float(os.environ.get("RA2YRCPP_RECYCLE_GAP", "8")))
        self.use_fast = os.environ.get("RA2YRCPP_FASTBRIDGE") == "1"
        self.fs = None
        self._last_snap = None
        self.M = None
        self.gm = (GameManager(game_dir=self.game_dir, ws_port=port)
                   if self.game_dir else GameManager(ws_port=port))
        self._start_loop()

    # ------------------------------------------------------------------ loop
    def _start_loop(self) -> None:
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()

    def _rebuild_connection(self) -> None:
        """Throw away the event loop/thread and build a fresh pyra2yr client.

        pyra2yr's websocket client does not survive a game-process restart: its
        retry loop gives up after ~15 s while the game needs 40-60 s to load,
        and stopping/reusing the same loop leaves tasks that raise
        "no running event loop". Recreating the whole loop is the only reliable
        way to reconnect.
        """
        # Close the old client's websocket connections FIRST: destroying
        # the loop leaves them half-open server-side, and such a leaked
        # connection has its own command-id sequence that cross-talks with
        # the fresh client (we caught GetGameState receiving a ProduceOrder
        # result - 2026-10-16 multi-run).  A graceful stop closes sockets.
        if self.M is not None and self._loop is not None:
            try:
                fut = asyncio.run_coroutine_threadsafe(
                    self.M.stop(), self._loop)
                fut.result(timeout=5)
            except Exception:
                pass
        # Cancel every remaining task before tearing the loop down: without
        # this, each pending pyra2yr task logs a "Task was destroyed" /
        # "coroutine ignored GeneratorExit" traceback at loop close (the log
        # flood the user saw on 2026-10-16).
        if self._loop is not None:
            try:
                async def _drain():
                    cur = asyncio.current_task()
                    tasks = [t for t in asyncio.all_tasks() if t is not cur]
                    for t in tasks:
                        t.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                fut = asyncio.run_coroutine_threadsafe(_drain(), self._loop)
                fut.result(timeout=5)
            except Exception:
                pass
        try:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)
        except Exception:
            pass
        try:
            if self._thread is not None:
                self._thread.join(timeout=3)
        except Exception:
            pass
        self.M = None
        self.executor = None
        self._start_loop()

    def _run(self, coro, timeout: float = 180.0):
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    async def await_on_loop(self, coro, timeout: float = 6.0):
        """Await a pyra2yr coroutine from a loop that is not this env's own.

        ``M`` and every Future it returns are bound to ``self._loop``, so a
        driver that awaits one of its coroutines directly inside its own
        ``asyncio.run`` either raises ``RuntimeError: <Queue ...> is bound to a
        different event loop`` or hangs until its timeout and leaves the task
        running here.  teacher_build2 (2026-10-22) measured both: env127's place
        query raised the Queue error with ``tasks=247`` backed up on the env
        loop, env126 hit ``DAGGER_PLACE_ERR ... TimeoutError`` on every twelfth
        decision from step 744 on, and neither instance survived 900 decisions.
        That is the same half-open-connection leak this class already tears down
        in :meth:`_rebuild_connection`, so the crossing has to go through here.
        """
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(fut),
                                          timeout=timeout)
        except asyncio.TimeoutError:
            fut.cancel()
            raise

    # ------------------------------------------------------------------ gym
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._inplace_since_process = 0
        # Synchronous retry loop: pyra2yr needs a brand-new event loop after a
        # game restart, and doing that from inside the loop would deadlock.
        last_err = None
        for attempt in range(8):
            if self._rebuild_pending:
                self._rebuild_connection()
                self._rebuild_pending = False
            try:
                return self._run(self._async_reset(), timeout=220)
            except Exception as e:            # noqa: BLE001
                last_err = e
                self._rebuild_pending = True
                time.sleep(5)
        raise RuntimeError(f"cannot connect to the game: {last_err}")

    def reset_inplace(self):
        """In-process match restart (serve-mode dll).

        Raises on failure so callers can fall back to a full process restart.
        """
        if self._inplace_since_process >= self.inplace_restart_limit:
            # The scenario reload path is not re-entrant without bound in the
            # original engine (repeated StartScenario eventually corrupts the
            # HouseClass pointer table).  Recycle the process on a fixed
            # schedule; this is a planned clean restart, not an error
            # fallback.
            worker_lock = getattr(self, "process_recycle_worker_lock", None)
            if worker_lock is None:
                return self._process_recycle_serialized()
            with worker_lock:
                return self._process_recycle_serialized()
        out = self._run(self._async_reset_inplace(), timeout=150)
        self._inplace_since_process += 1
        self.last_restart_kind = "inplace"
        return out

    def _wait_recycle_gap(self) -> None:
        if self.process_recycle_gap <= 0.0:
            return
        last_obj = self.process_recycle_last
        last = (float(last_obj.value) if last_obj is not None
                else float(_PROCESS_RECYCLE_LAST))
        wait = self.process_recycle_gap - (time.time() - last)
        if wait > 0.0:
            time.sleep(wait)

    def _mark_recycle_done(self) -> None:
        global _PROCESS_RECYCLE_LAST
        last_obj = self.process_recycle_last
        if last_obj is not None:
            last_obj.value = time.time()
        else:
            _PROCESS_RECYCLE_LAST = time.time()

    def _process_recycle_serialized(self):
        lock = self.process_recycle_lock
        if lock is None:
            return self._process_recycle()
        with lock:
            self._wait_recycle_gap()
            out = self._process_recycle()
            self._mark_recycle_done()
            return out

    def _process_recycle(self):
        self.last_restart_kind = "process"
        self._inplace_since_process = 0
        print("[restart] process recycle after %d in-place restarts"
              % self.inplace_restart_limit, flush=True)
        try:
            self.gm.stop_game()
        except Exception:
            pass
        self._rebuild_pending = True
        return self.reset()

    def step(self, action):
        return self._run(self._async_step(action))

    def close(self):
        try:
            if self.M is not None:
                self._run(self._stop_manager(), timeout=10)
        except Exception:
            pass
        try:
            self.gm.stop_game()
        except Exception:
            pass
        try:
            self.gm.stop_tunnel()
        except Exception:
            pass
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3)

    # ------------------------------------------------------------- internals
    async def _async_reset(self):
        from pyra2yr.test_util import ExManager
        from .game_manager import wait_for_match_async
        self._pending_restart_nonce = None

        # The pyra2yr client cannot be stopped and restarted cleanly inside one
        # process (leftover websocket retry tasks -> "no running event loop"
        # and a hung second connect). So: create the Manager ONCE and keep it
        # for the whole training run. Its client retries on its own when the
        # game process is replaced by the external watchdog.
        import subprocess
        # (Re)launch whenever no game process is alive — regardless of whether
        # a client object still exists: a stale client can never see the new
        # process (pyra2yr does not survive restarts), so force a rebuild.
        if self.auto_launch and not self.gm.is_game_running():
            self.gm.ensure_tunnel()
            from .game_manager import hidden_desktop_startupinfo
            proc = subprocess.Popen(
                [str(self.gm.game_dir / "gamemd-spawn-ra2yrcpp.exe"),
                 "-SPAWN", "-CD", "-LOG"],
                cwd=str(self.gm.game_dir),
                startupinfo=hidden_desktop_startupinfo(),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # a restart_req left over from a failed attempt would be
            # replayed by this fresh process as a spurious restart
            try:
                (self.gm.game_dir / "restart_req").unlink(missing_ok=True)
            except OSError:
                pass
            # "Headless": cnc-ddraw re-centers the window on every launch, so
            # move it off-screen as soon as it exists (farm runs must not
            # cover the desktop). Rendering keeps running.
            try:
                import threading
                from .game_manager import move_window_offscreen
                threading.Thread(target=move_window_offscreen,
                                 args=(proc.pid, 30.0), daemon=True).start()
            except Exception:
                pass
            # Attach immediately (no blind 50 s sleep): the ws server comes up
            # with the process and the client retries ~15 s, so the MCV can be
            # deployed seconds after the match starts instead of ~50 s later.
            self._rebuild_pending = True
            raise RuntimeError("game relaunched -> rebuild connection")

        if self.M is None:
            self.M = ExManager(address="127.0.0.1", port=self.port,
                               poll_frequency=(2 if self.use_fast
                                               else self.poll_frequency))
            _supervise_manager(self.M)
            await asyncio.sleep(0.3)      # just let the poll loop spin up
            self.executor = ActionExecutor(self.M)

        # Wait until a live match is visible (the watchdog owns launching).
        ok = await wait_for_match_async(timeout=180, manager=self.M)
        if not ok:
            # The game was restarted by the watchdog (e.g. our commander lost
            # the previous match). The stale websocket client will never see
            # the new process, so force a full rebuild on the next attempt.
            self._rebuild_pending = True
            raise RuntimeError("no live match -> will rebuild connection")
        s_check = self.M.state.s
        me_check = T.my_house(s_check) if s_check is not None else None
        if me_check is not None and me_check.defeated:
            # Attached to a match that already ended (e.g. the AI rushed the
            # AFK player while the map was loading): force a fresh match.
            try:
                self.gm.stop_game()
            except Exception:
                pass
            self._rebuild_pending = True
            raise RuntimeError("attached to a finished match -> relaunch")

        self.executor = ActionExecutor(self.M)
        if self.use_fast:
            if self.fs is not None:
                self.fs.close()
            self.fs = FastState(self.port)
            if not self.fs.open(10):
                self.fs = None
        if self.fs is not None and self.executor is not None:
            self.executor.attach_faststate(self.fs)
        self._auto_restart_pending = False
        self._seen_terminal_seq = 0
        self._restart_epoch_seen = 0
        if self.fs is not None:
            meta = self.fs.meta()
            if meta is not None:
                self._seen_terminal_seq = int(meta["terminal_seq"])
                self._restart_epoch_seen = int(meta["restart_seq"])
        self._last_snap = None
        self._cached_mask = None
        self.steps = 0
        self.episode_reward = 0.0
        s = self.M.state.s
        self._prev_value = self._side_value(s)
        self._prev_bld = float(sum(1 for o in T.my_objects(s)
                                   if T.is_building(o)))
        self.opening_done = False
        self.opening_dead = False
        self._open_dead_streak = 0
        self._openlabel_fails = {}
        self._last_move_action = None
        self._last_move_step = -99
        return self._observe(), {"frame": s.current_frame}

    def _refresh_fast_meta(self):
        """Refresh the terminal/restart generations after a reset."""
        if self.fs is None:
            return None
        meta = self.fs.meta()
        if meta is not None:
            self._seen_terminal_seq = int(meta["terminal_seq"])
            self._restart_epoch_seen = int(meta["restart_seq"])
        return meta

    @staticmethod
    def _terminal_outcome(kind: int):
        if int(kind) == 2:
            return "win", REWARD_WIN
        return "loss", REWARD_LOSS

    def _mark_terminal(self, meta, baseline: int):
        """Record a DLL-owned terminal event and its restart generation."""
        self._seen_terminal_seq = int(meta["terminal_seq"])
        self._auto_restart_pending = True
        self._auto_restart_baseline = int(baseline)

    async def _async_reset_inplace(self):
        from .game_manager import (restart_in_place_async,
                                    wait_for_fast_restart_async)

        if self.M is None or not self.gm.is_game_running():
            raise RuntimeError("no live game for inplace restart")
        # A step may fail before it reaches the end-of-step terminal check.
        # Recover the same event from the shared-memory header here.
        if self.fs is not None:
            meta = self.fs.meta()
            if (meta is not None
                    and int(meta["terminal_seq"]) > self._seen_terminal_seq):
                self._mark_terminal(meta, self._restart_epoch_seen)
        nonce = self._pending_restart_nonce
        self._pending_restart_nonce = None
        self._last_snap = None
        s = self.M.state.s
        frame_before = s.current_frame if s is not None else 0
        if frame_before <= 0 and nonce is None and not self._auto_restart_pending:
            raise RuntimeError("no frame baseline for inplace restart")
        def _resume_ok(st):
            h = T.my_house(st)
            return st.current_frame > 0 and h is not None and not h.defeated

        if self._auto_restart_pending:
            if self.fs is None:
                raise RuntimeError("auto restart needs fastbridge")
            dt = await wait_for_fast_restart_async(
                self.fs, self._auto_restart_baseline)
        else:
            meta = self.fs.meta() if self.fs is not None else None
            if (meta is not None
                    and (int(meta.get("capabilities", 0)) & 2)):
                # Prefer the shared-memory request for timeout resets too.
                # It avoids the file-sentinel race and uses the same
                # restart_seq/restart_pending acknowledgement as auto
                # terminal restarts.
                baseline = int(meta["restart_seq"])
                self.fs.request_restart(
                    "shm%d" % int(time.time() * 1000))
                dt = await wait_for_fast_restart_async(self.fs, baseline)
            else:
                dt = await restart_in_place_async(
                    self.gm, self.M, frame_before, nonce=nonce,
                    resume_check=_resume_ok if nonce is not None else None)
        self._auto_restart_pending = False
        self._refresh_fast_meta()
        # give the 60-tick cells-skip time to elapse before observing
        await asyncio.sleep(2.0)
        self.executor = ActionExecutor(self.M)
        if self.fs is not None:
            self.executor.attach_faststate(self.fs)
        self.steps = 0
        self._cached_mask = None
        self.episode_reward = 0.0
        s = self.M.state.s
        if s is None:
            raise RuntimeError("state lost after inplace restart")
        self._prev_value = self._side_value(s)
        self._prev_bld = float(sum(1 for o in T.my_objects(s)
                                   if T.is_building(o)))
        self.opening_done = False
        self.opening_dead = False
        self._open_dead_streak = 0
        self._openlabel_fails = {}
        self._last_move_action = None
        self._last_move_step = -99
        print("[inplace] restart ok in %.1fs (frame=%s)"
              % (dt, s.current_frame if s is not None else None), flush=True)
        return self._observe(), {"frame": s.current_frame if s else 0}

    async def _async_step(self, action: int):
        _t0 = time.perf_counter()
        epoch0 = self._restart_epoch_seen
        meta0 = self.fs.meta() if self.fs is not None else None
        if (meta0 is not None
                and int(meta0["terminal_seq"]) > self._seen_terminal_seq):
            # The DLL already saw the terminal edge, possibly while the
            # previous command round-trip was blocked.  Do not spend another
            # action/15s timeout on the old match.
            kind = int(meta0["terminal_kind"])
            self._mark_terminal(meta0, epoch0)
            snap = self.fs.read()
            self._last_snap = snap
            self.steps += 1
            outcome, outcome_reward = self._terminal_outcome(kind)
            self.episode_reward += outcome_reward
            return self._observe(), float(outcome_reward), True, False, {
                "frame": int(snap["frame"]) if snap is not None else 0,
                "episode_reward": self.episode_reward,
                "outcome": outcome,
            }
        s0 = self.M.state.s
        # Mask computation scans every object in the map (~60 ms); action
        # validity changes slowly, so recompute every 4th step only.
        if self._cached_mask is None or self.steps % 4 == 0:
            self._cached_mask = self.executor.mask(s0)
        mask = self._cached_mask
        _t_mask = time.perf_counter()

        # 1) Structures and units run in PARALLEL, exactly like a human player:
        #    the construction yard is busy with a building while the barracks
        #    and war factory each keep producing their own units. Serialising
        #    them ("wait for the whole opening to finish first") made the AI
        #    look like it never built an army - the user's complaint.
        scripted = None
        if not self.opening_done and self.steps % 4 == 0:
            try:
                scripted = await asyncio.wait_for(
                    self._advance_opening(s0), timeout=15)
            except Exception as e:
                scripted = f"opening error: {type(e).__name__}"

        # unit production: starts as soon as the first producing structure
        # exists (barracks -> infantry, war factory -> vehicles/miners)
        if self.steps % 8 == 0:
            try:
                prod = await asyncio.wait_for(
                    self._keep_producing(s0), timeout=15)
                if prod:
                    scripted = (scripted + " | " if scripted else "") + prod
            except Exception as e:
                msg = f"keep-prod error: {type(e).__name__}"
                scripted = (scripted + " | " if scripted else "") + msg

        # 2) policy action (military, or a build order of its own choosing)
        if mask[int(action)] == 0:
            action = int(Action.NOOP)
        # During the scripted opening the policy must not fight the script for
        # the build queue - restrict it to military actions until the war
        # factory exists.
        if not self.opening_done and int(action) in {
                int(Action.BUILD_POWER), int(Action.BUILD_REFINERY),
                int(Action.BUILD_BARRACKS), int(Action.BUILD_WAR_FACTORY),
                int(Action.BUILD_RADAR)}:
            action = int(Action.NOOP)
        _MOVEISH = (int(Action.ATTACK), int(Action.DEFEND),
                    int(Action.SCOUT), int(Action.HOLD))
        if (int(action) in _MOVEISH and self.move_cooldown
                and self.steps - self._last_move_step < self.move_cooldown):
            # A move order issued < move_cooldown steps ago is still in
            # effect; re-issuing re-runs army pathing and drags the engine.
            info = {"ok": True, "msg": "move-cooldown"}
        else:
            info = await self.executor.execute(action, s0)
            if int(action) in _MOVEISH:
                self._last_move_step = self.steps
        if scripted:
            info["opening"] = scripted
        _t_action = time.perf_counter()
        # Placement is comparatively expensive (one PlaceQuery round-trip per
        # finished building) - amortise it instead of paying it every step.
        if self.steps % 12 == 0:
            try:
                n = await asyncio.wait_for(self.executor.place_pending(s0), timeout=6)
                if n:
                    info["placed"] = n
            except Exception:
                pass
        # Advance the sim: frame-based pacing in farm mode (exact frame_skip
        # engine frames per decision), wall-clock in legacy mode.
        if self.frame_skip:
            if self.fs is not None:
                snap0 = self.fs.read()
                base = (snap0["frame"] if snap0 is not None
                        else (s0.current_frame if s0 is not None else 0))
                f_target = base + int(self.frame_skip)
                t_deadline = time.perf_counter() + 5.0
                while time.perf_counter() < t_deadline:
                    _, fr = self.fs.frame()
                    if fr is not None and fr >= f_target:
                        break
                    await asyncio.sleep(0.004)
            else:
                base = (s0.current_frame if s0 is not None
                        else self.M.state.s.current_frame)
                f_target = base + int(self.frame_skip)
                t_deadline = time.perf_counter() + 5.0
                while time.perf_counter() < t_deadline:
                    s_now = self.M.state.s
                    if s_now is not None and s_now.current_frame >= f_target:
                        break
                    # Gentle polling: a 2 ms busy loop hammers the ws provider
                    # and drags the engine from ~650 fps down to double digits.
                    await asyncio.sleep(0.01)
        else:
            await asyncio.sleep(STEP_SECONDS)
        snap = None
        if self.fs is not None:
            snap = self.fs.read()
            self._last_snap = snap
        s1 = self.M.state.s if snap is None else None
        _t_end = time.perf_counter()
        self.step_times.append(_t_end - _t0)
        if len(self.step_times) >= 50:
            avg = sum(self.step_times) / len(self.step_times)
            info["avg_step_s"] = round(avg, 3)
            info["timing"] = (f"mask={(_t_mask-_t0)*1000:.0f}ms "
                              f"action={(_t_action-_t_mask)*1000:.0f}ms "
                              f"total={( _t_end-_t0)*1000:.0f}ms")
            self.step_times.clear()
        self.steps += 1

        # match over?  (fast path: from the snapshot; else from the proto)
        terminated = False
        truncated = False
        outcome_reward = 0.0
        outcome = None
        if snap is not None:
            hs = snap["houses"]
            cp = (np.nonzero(hs[:, 4] & 2)[0] if len(hs)
                  else np.array([], dtype=int))
            me_flags = int(hs[int(cp[0]), 4]) if len(cp) else 0
            frame_val = int(snap["frame"])
            if frame_val == 0:
                terminated = True
                outcome = "died"
            elif me_flags & 1:
                terminated = True
                outcome_reward = -1.0
                outcome = "loss"
            elif me_flags & 4:
                terminated = True
                outcome_reward = 1.0
                outcome = "win"
        else:
            me = T.my_house(s1) if s1 is not None else None
            frame_val = s1.current_frame if s1 is not None else 0
            if s1 is None or s1.current_frame == 0:
                terminated = True
                outcome = "died"
            elif me is not None and me.defeated:
                terminated = True
                outcome_reward = -1.0
                outcome = "loss"
            elif me is not None and me.is_winner:
                terminated = True
                outcome_reward = 1.0
                outcome = "win"

        # The DLL publishes the terminal generation before restarting.  This
        # check must win over a snapshot that may already be from the new match
        # (the auto restart can complete while this coroutine is still
        # unwinding a blocked command).
        meta1 = self.fs.meta() if self.fs is not None else None
        terminal_event = False
        if (meta1 is not None
                and int(meta1["terminal_seq"]) > self._seen_terminal_seq):
            kind = int(meta1["terminal_kind"])
            self._mark_terminal(meta1, epoch0)
            outcome, outcome_reward = self._terminal_outcome(kind)
            terminated = True
            terminal_event = True
        elif meta1 is not None:
            self._restart_epoch_seen = int(meta1["restart_seq"])
        if outcome in ("loss", "win") and not terminal_event:
            # Compatibility path for an older DLL without terminal_seq:
            # retain the file-sentinel request, but never write it after the
            # new shared-memory handshake has already handled the match.
            self._preissue_restart()
        if self.steps >= self.max_steps:
            truncated = True
            outcome = outcome or "timeout"

        if terminal_event:
            shape = 0.0
        elif snap is not None:
            shape = (self._shaping_fast(snap)
                     if (not terminated or outcome_reward) else 0.0)
        else:
            shape = (self._shaping(s1)
                     if (not terminated or outcome_reward) else 0.0)
        reward = outcome_reward + shape
        self.episode_reward += reward
        return self._observe(), float(reward), terminated, truncated, {
            **info, "frame": frame_val,
            "episode_reward": self.episode_reward,
            "outcome": outcome,
        }

    def _preissue_restart(self):
        """Legacy-DLL fallback: write the restart request at defeat detection."""
        if not getattr(self, "inplace_restart", False):
            return
        if self.fs is not None:
            meta = self.fs.meta()
            if meta is not None and (int(meta.get("capabilities", 0)) & 1):
                # The DLL owns terminal loss/win restarts.  Writing a file
                # request here would race the auto restart and can be replayed
                # as a spurious restart in the next match.
                return
        try:
            nonce = "pre%d" % int(time.time() * 1000)
            tmp = self.gm.game_dir / "restart_req.tmp"
            tmp.write_text(nonce + "\n")
            os.replace(tmp, self.gm.game_dir / "restart_req")
            self._pending_restart_nonce = nonce
        except OSError:
            pass

    def _side_value_fast(self, snap):
        """(my_hp, enemy_hp, money, my_buildings) from the snapshot."""
        hs = snap["houses"]
        objs = snap["objects"]
        cp = (np.nonzero(hs[:, 4] & 2)[0] if len(hs)
              else np.array([], dtype=int))
        if not len(cp):
            return (0.0, 0.0, 0.0, 0.0)
        me = int(cp[0])
        me_self = int(hs[me, 0])
        money = float(hs[me, 1].astype(np.int32))
        if not len(objs):
            return (0.0, 0.0, money, 0.0)
        on_map = (objs[:, 6] & 1).astype(bool)
        is_bld = (objs[:, 6] & (1 << 9)).astype(bool)
        house = objs[:, 2]
        hp = objs[:, 5].astype(np.int32)
        mine_m = on_map & (house == me_self)
        mine = float(hp[mine_m & ~is_bld].sum())
        real = set()
        for i in range(len(hs)):
            if snap["factions"][i] in ("Neutral", "Special"):
                continue
            if int(hs[i, 4]) & 1:
                continue
            real.add(int(hs[i, 0]))
        theirs = 0.0
        if real:
            m = on_map & np.isin(house, list(real)) & (house != me_self)
            theirs = float(hp[m].sum())
        my_bld = float((mine_m & is_bld).sum())
        return (mine, theirs, money, my_bld)

    def _shaping_fast(self, snap) -> float:
        if snap is None or self._prev_value is None:
            return 0.0
        mine, theirs, money, n_bld = self._side_value_fast(snap)
        pm, pt = self._prev_value
        self._prev_value = (mine, theirs)
        # Combat shaping must be strong enough to make losing units/assets
        # matter against the immediate reward from ordering an attack.
        # Losing our own units is worse than the symmetric HP delta: otherwise
        # a policy can farm enemy HP while repeatedly feeding the army.
        combat = ((pt - theirs) -
                  REWARD_OWN_LOSS_WEIGHT * (pm - mine)) / 1000.0
        build_bonus = REWARD_BUILD_BONUS * (n_bld - self._prev_bld)
        self._prev_bld = n_bld
        idle_penalty = _idle_penalty(money)
        return REWARD_COMBAT_SCALE * combat + build_bonus - idle_penalty

    async def _stop_manager(self):
        if self.M is not None:
            try:
                await asyncio.wait_for(self.M.stop(), timeout=5)
            except Exception:
                pass
            self.M = None
            self.executor = None

    def _observe(self) -> dict:
        s = self.M.state.s if self.M else None
        if self.fs is not None:
            snap = (self._last_snap if self._last_snap is not None
                    else self.fs.read())
            if snap is not None:
                grid, glob = encode_fast(snap, self.encoder.map_cells)
                mask = self._cached_mask
                if mask is None and self.executor is not None and s is not None:
                    mask = self.executor.mask(s)
                    self._cached_mask = mask
                extra = np.array([
                    min(self.steps / 1000.0, 2.0),
                    float(np.sum(mask)) / N_ACTIONS if mask is not None else 0.0,
                ], dtype=np.float32)
                return {"grid": grid,
                        "global": np.concatenate([glob, extra])}
        if s is None:
            return {"grid": np.zeros((GRID_CHANNELS, GRID_SIZE, GRID_SIZE), np.float32),
                    "global": np.zeros((GLOBAL_DIM + 2,), np.float32)}
        grid, glob = self.encoder.encode(s)
        # Reuse the mask cached by the step (recomputing it here — twice! —
        # was ~120 ms of every env step).
        mask = self._cached_mask
        if mask is None and self.executor is not None:
            mask = self.executor.mask(s)
            self._cached_mask = mask
        # append two engine-side scalars the encoder does not know about
        extra = np.array([
            min(self.steps / 1000.0, 2.0),
            float(np.sum(mask)) / N_ACTIONS if mask is not None else 0.0,
        ], dtype=np.float32)
        return {"grid": grid, "global": np.concatenate([glob, extra])}

    # ------------------------------------------------------------- rewards
    async def _advance_opening(self, state):
        """Drive the scripted opening; returns a short status string or None.

        Steps: deploy the MCV, then build power -> refinery -> barracks ->
        war factory (see OPENING_ORDER). Only one order is issued per call so
        the build queue is never spammed.
        """
        me = T.my_house(state)
        if me is None:
            return None
        # 1) unpack the MCV first - nothing can be built without a con-yard
        if T.my_conyard(state, self.M.state) is None:
            mcv = T.my_mcv(state)
            if mcv is None:
                # A razed yard with no MCV left is a loss, not a stall.  The
                # streak absorbs the frames between reset and the first state
                # that names the MCV.
                self._open_dead_streak = getattr(
                    self, "_open_dead_streak", 0) + 1
                if opening_dead(self._open_dead_streak):
                    self.opening_dead = True
                    return "opening dead: no MCV and no con-yard"
                return "no MCV and no con-yard?"
            self._open_dead_streak = 0
            # MCV deployment takes several seconds of game time; re-issuing the
            # order every step would keep cancelling it, so wait it out.
            if getattr(mcv, "deploying", False) or getattr(mcv, "undeploying", False):
                return "MCV deploying ..."
            try:
                # deploy_mcv() issues the order AND waits for the construction
                # yard to appear - a bare deploy() gets cancelled if we poll
                # too eagerly.
                await asyncio.wait_for(self.M.deploy_mcv(), timeout=40)
                return "MCV deployed -> con-yard"
            except Exception as e:
                return f"deploy_mcv: {type(e).__name__}"
        # 2) build order
        # Never queue the next building while one is still waiting to be
        # placed: the game allows only one at a time, and produce_and_place
        # would otherwise block for its full timeout on every attempt.
        pending = opening_blocked(state.objects, me)
        if pending:
            return "waiting for placement ..."
        # Ask the dependency planner what to build next instead of walking a
        # hardcoded list (see docs/game-rules.md 3.1 - the real graph has the
        # war factory depending on BOTH barracks and con-yard, the radar on the
        # refinery, the lab on the war factory, ...).
        owned = []
        try:
            owned = self._owned_building_names(state)
            fk = T.faction_key(me.faction)
            prefix = {"Alliance": "Allied", "Arabs": "Soviet",
                      "YuriCountry": "Yuri"}.get(fk, "Allied")
            want_name = plan_next(self.executor.sm, self.build_goals,
                                  owned, faction_prefix=prefix)
        except Exception:
            want_name = None
        if want_name:
            # Use pyra2yr's own high-level helper. produce_and_place() issues
            # the order, waits for completion, queries a legal spot AND places
            # it - clearing the selection first, which is exactly what our
            # hand-rolled version kept getting wrong ("矿场一直没放下来").
            # It blocks until finished, which is fine: the base is built once
            # per episode.
            t = T.find_type(self.executor.sm, f"^{re.escape(want_name)}$")
            if t is not None:
                try:
                    cy = T.my_conyard(state, self.executor.sm)
                    if cy is None:
                        return "no con-yard"
                    from pyra2yr.util import coord2array
                    await asyncio.wait_for(
                        self.M.produce_and_place(t, coord2array(cy.coordinates)),
                        timeout=90)
                    return f"{want_name} built+placed"
                except asyncio.TimeoutError:
                    self._openlabel_fails[want_name] = \
                        self._openlabel_fails.get(want_name, 0) + 1
                    return f"{want_name}: build timeout"
                except Exception as e:
                    return f"{want_name} failed: {type(e).__name__}"

        # Planner satisfied all requested goals.  Without this check the
        # legacy OPENING_ORDER fallback keeps looking for optional defenses
        # and can queue a second power plant forever in a harness that only
        # requested a minimal base.
        try:
            if owned and all(
                any(re.search(pattern, name, re.I) for name in owned)
                for pattern in self.build_goals
            ):
                self.opening_done = True
                return "opening complete (planner)"
        except Exception:
            pass

        # legacy fallback: the hand-written order below is only used when the
        # planner cannot resolve anything (e.g. name patterns changed).
        for label, pattern, want in OPENING_ORDER:
            # Back off permanently-failing goals instead of spamming the
            # build queue with one rejected order every step.
            if self._openlabel_fails.get(label, 0) >= 5:
                continue
            # Do not start the next building while anything is still waiting to
            # be placed - otherwise unplaced buildings pile up (and the game
            # only ever lets one exist at a time).
            if opening_blocked(state.objects, me):
                return "waiting for placement ..."
            t = T.find_type(self.executor.sm, pattern)
            if t is None:
                continue
            # Count BOTH finished (on_map) and finished-but-not-placed objects:
            # a building that is still in "ready to place" limbo already
            # satisfies the slot, and counting only on_map objects made the
            # script queue a second building while the first was unplaced.
            mine_of_type = [o for o in state.objects
                            if o.pointer_house == me.self
                            and o.pointer_technotypeclass == t.pointer_self]
            if len(mine_of_type) >= want:
                continue
            # Is a building of this type already being produced? Every
            # construction yard exposes itself as a factory whose `object` is
            # whatever it is currently building (verified with diag_factories).
            # Re-issuing the order returns code=1 and just spams the queue.
            try:
                in_queue = False
                for f in self.executor.sm.query_factories(h=me):
                    try:
                        obj = f.object.get() if f.object is not None else None
                    except Exception:
                        obj = None
                    if obj is not None and \
                            obj.pointer_technotypeclass == t.pointer_self:
                        in_queue = True
                        break
            except Exception:
                in_queue = False
            if in_queue:
                return f"{label} building ..."
            try:
                res = await asyncio.wait_for(
                    self.M.M.start_production(t), timeout=10)
                code = getattr(res, "result_code", None)
                if code not in (0, None):
                    self._openlabel_fails[label] = \
                        self._openlabel_fails.get(label, 0) + 1
                return f"{label} queued(code={code})"
            except Exception:
                return None
        # 3) everything built
        self.opening_done = True
        return "opening complete"

    async def _keep_producing(self, state):
        """Keep the army flowing once the base exists: build infantry from the
        barracks and vehicles from the war factory, one order at a time.

        This is what "会爆兵" means - without it the agent builds a base and
        then just sits there.
        """
        me = T.my_house(state)
        if me is None:
            return None
        # one order per call; alternate infantry / vehicle
        # Pick what we can actually build right now: infantry from the
        # barracks as soon as it exists, vehicles/miners once the war factory
        # is up. (Previously this cycled blindly and kept trying to queue
        # miners before a war factory existed -> code=1 forever.)
        want = PRODUCE_CYCLE[(self.steps // 10) % len(PRODUCE_CYCLE)]
        barracks = T.find_type(
            self.executor.sm,
            T.BUILDINGS[T.faction_key(me.faction)]["barracks"],
        )
        has_barracks = barracks is not None and any(
            o.pointer_technotypeclass == barracks.pointer_self and
            o.pointer_house == me.self for o in state.objects)
        wf = T.find_type(self.executor.sm, r"War\s+Factory")
        has_wf = wf is not None and any(
            o.pointer_technotypeclass == wf.pointer_self and
            o.pointer_house == me.self for o in state.objects)
        if want == "infantry" and not has_barracks:
            return "keep-prod no-barracks:infantry"
        if want in ("miner", "vehicle") and not has_wf:
            if not has_barracks:
                return "keep-prod no-barracks:waiting"
            want = "infantry"
        order = want
        fk = T.faction_key(me.faction)
        pattern = T.UNIT_PATTERNS.get(fk, {}).get(order)
        if pattern is None:
            return f"keep-prod no-pattern:{order}"
        t = T.find_type(self.executor.sm, pattern)
        if t is None:
            return f"keep-prod no-type:{order}"
        if me.money < t.cost * 2:
            return f"keep-prod low-money:{order}:{me.money}<{t.cost * 2}"
        # Don't spam THIS unit type: check only the factory that produces it.
        # (Checking "any factory busy" would block training while the
        # construction yard is placing a building, which made the AI look like
        # it never produced units.)
        try:
            for f in self.executor.sm.query_factories(h=me):
                fo = f.get()
                obj = f.object.get() if (fo is not None and f.object is not None) else None
                if obj is not None and \
                        obj.pointer_technotypeclass == t.pointer_self:
                    return f"keep-prod busy:{order}"
        except Exception:
            return "keep-prod factory-query-error"
        try:
            if self.executor.fast_cmd and self.executor.fs is not None:
                seq = self.executor.fs.enqueue_produce(
                    t.pointer_self, t.array_index, t.type)
                if seq:
                    return f"train {order} shm seq={seq}"
            res = await asyncio.wait_for(
                self.executor.M.M.start_production(t), timeout=10)
            code = getattr(res, "result_code", None)
            return f"train {order} code={code}"
        except Exception as e:
            return f"keep-prod start-error:{type(e).__name__}"

    def _owned_building_names(self, state) -> list[str]:
        """Names of building types I already own (for the dependency planner)."""
        me = T.my_house(state)
        if me is None or self.executor is None:
            return []
        ptrs = {o.pointer_technotypeclass for o in state.objects
                if o.pointer_house == me.self}
        names = []
        try:
            for t in self.executor.sm.query_type_class(p=".+"):
                if t.pointer_self in ptrs:
                    names.append(t.name)
        except Exception:
            pass
        return names

    def _side_value(self, state) -> tuple[float, float]:
        """(my total military value, enemy total military value) using raw HP as
        a cheap proxy - exact unit costs would need per-type lookups."""
        if state is None:
            return (0.0, 0.0)
        me = T.my_house(state)
        if me is None:
            return (0.0, 0.0)
        mine = sum(o.health for o in T.my_objects(state)
                   if not T.is_building(o))
        theirs = sum(o.health for o in T.enemy_objects(state))
        return (float(mine), float(theirs))

    def _shaping(self, state) -> float:
        if state is None or self._prev_value is None:
            return 0.0
        me = T.my_house(state)
        if me is None:
            return 0.0
        mine, theirs = self._side_value(state)
        pm, pt = self._prev_value
        self._prev_value = (mine, theirs)

        combat = ((pt - theirs) -
                  REWARD_OWN_LOSS_WEIGHT * (pm - mine)) / 1000.0
        # Expansion bonus: every finished building is worth something. Without
        # it the policy has no incentive to build at all (combat-only reward).
        n_bld = float(sum(1 for o in T.my_objects(state) if T.is_building(o)))
        build_bonus = REWARD_BUILD_BONUS * (n_bld - self._prev_bld)
        self._prev_bld = n_bld
        eco = 0.0
        idle_penalty = _idle_penalty(me.money)
        # 2026-10-16: combat 0.02 -> 0.1. At 0.02 killing a 300 HP unit was
        # worth +0.006, far too small to shape an attacking policy - the 24k
        # checkpoint learned to turtle instead (0W/0L/5 timeout vs hard AI).
        return REWARD_COMBAT_SCALE * combat + build_bonus - idle_penalty

    # ------------------------------------------------------------------ misc
    def render(self):
        return None

    def action_masks(self) -> np.ndarray:
        """For sb3-contrib MaskablePPO."""
        s = self.M.state.s if self.M else None
        if self.executor is None:
            return np.ones(N_ACTIONS, dtype=np.int8)
        return self.executor.mask(s)

