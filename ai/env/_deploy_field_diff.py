"""Find the real infantry ``deployed`` field by diffing object memory.

The bridge has no infantry deploy observable: ``ClassParser::Infantry()`` never
wrote ``deployed``, and the candidate accessor ``TechnoClass::IsDeployed()``
(0x6EF9E0) reads 1 for every live foot soldier, so it cannot be the state
(measured 2026-10-21 with ``_deploy_native_probe.py``).  Guessing more
addresses is how the last two conclusions went wrong, so this harness measures
instead: it dumps the whole object as u32 words through the read-only
``FASTCMD_OP_FIELD_PROBE`` ring opcode across deploy / undeploy transitions and
keeps only the words that are *stable inside each state and different across
states*.  The window is opcode 1 (click-event Deploy) -> MOVE -> Guard stance;
opcode 4 (``DeployObject``) is opt-in, because calling it raw on a live GI froze
the game thread in the 2026-10-21 run.  Every sample is written to a JSON
sidecar as it is taken, so an engine that wedges mid-run costs a window, not the
match.

One instance, one hidden game; spawn.ini is restored and the game is closed on
the way out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

import numpy as np  # noqa: E402

from env.actions import Action  # noqa: E402
from env.commander_contract import QueueKind  # noqa: E402
from env.eval_commander_bc import set_handicap, set_key, set_units  # noqa: E402
from env.native_commander_adapter import NATIVE_MOVE, OBJECT_ON_MAP  # noqa: E402
from env.ra2_env import RA2Env  # noqa: E402
from env.ra2_rules import Capabilities  # noqa: E402
from env.train_commander_ppo_v2 import (build_bundle, resolve_instance,  # noqa: E402
                                        run_opening)

NATIVE_DEPLOY = 1          # UNIT_ACTION_DEPLOY -> click_event(NETWORK_EVENT_Deploy)
NATIVE_TRY_TO_DEPLOY = 4   # UNIT_ACTION_TRY_TO_DEPLOY -> DeployObject(0x7393C0)
MISSION_GUARD = 5

MODE_WORD, MODE_BYTE, MODE_WHAM, MODE_MISSION, MODE_ISDEP = 0, 1, 2, 3, 4


class Ring:
    """Batched field probes; the game thread drains the ring, so keep stepping."""

    def __init__(self, env, batch=180, timeout=30.0):
        self.env = env
        self.fs = env.fs
        self.batch = batch
        self.timeout = timeout

    def _drain(self, pairs):
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            st = [self.fs.command_state(s) for _, s in pairs]
            if st and all(x.get("state") in (2, 3) for x in st):
                return st
            self.env.step(int(Action.NOOP))
        return [self.fs.command_state(s) for _, s in pairs]

    def ask(self, probes):
        """probes: list of (object_ptr, offset, mode) -> {probe: slot dict}."""
        out = {}
        for i in range(0, len(probes), self.batch):
            pairs = []
            for probe in probes[i:i + self.batch]:
                seq = self.fs.enqueue_field_probe(probe[0], probe[1], probe[2])
                if not seq:
                    out[probe] = None      # ring full: leave the word missing
                    continue
                pairs.append((probe, seq))
            for (probe, _), st in zip(pairs, self._drain(pairs)):
                out[probe] = st
        return out

    def words(self, ptr: int, span: int):
        probes = [(ptr, off, MODE_WORD) for off in range(0, span, 4)]
        res = self.ask(probes)
        return {off: (res[(ptr, off, MODE_WORD)] or {}).get("reserved0")
                for _, off, _ in probes}

    def context(self, ptr: int):
        keys = [(ptr, 0, MODE_WHAM), (ptr, 0, MODE_MISSION), (ptr, 0, MODE_ISDEP),
                (ptr, 0x90, MODE_BYTE), (ptr, 0x81, MODE_BYTE),
                (ptr, 0x6C, MODE_WORD)]
        res = self.ask(keys)
        val = lambda k: (res.get(k) or {}).get("reserved0")  # noqa: E731
        return {"whatami": val(keys[0]), "mission": val(keys[1]),
                "isdeployed": val(keys[2]), "b90": val(keys[3]),
                "b81": val(keys[4]), "d6c": val(keys[5]),
                "code": {k[1:]: (res.get(k) or {}).get("code") for k in keys}}


def object_row(fs, pointer: int):
    snap = fs.read()
    if snap is None:
        return None
    objects = np.asarray(snap.get("objects"), dtype=np.uint32)
    if objects.size == 0:
        return None
    hits = np.nonzero(objects[:, 0] == np.uint32(pointer))[0]
    if not hits.size:
        return None
    row = objects[int(hits[0])]
    return {"slot": int(hits[0]), "type": int(row[1]), "x": int(row[3]),
            "y": int(row[4]), "health": int(row[5]), "flags": int(row[6]),
            "on_map": int(row[6]) & OBJECT_ON_MAP}


WINDOWS = [("opcode1_deploy", "A0", "B0"),
           ("opcode4_deploy", "A1", "B1"),
           ("guard_stance", "A2", "B2")]

# InfantryClass::SequenceAnim, measured in the first field-diff match: the
# deploy state is the animation sequence being played (Sequence enum), so the
# windows are grouped by what they actually show rather than by where they sit
# in the script.  Position-based grouping silently treated an already-deployed
# sample as an undeployed baseline and dropped the true candidate.
SEQ_OFF = 0x6C4
DEPLOYED_SEQS = (28, 29, 30)


def analyze(samples, span):
    """Report words that flip on a deploy order and stay put otherwise.

    A real state flag must read one value in every undeployed sample -- walking
    position, animation frame and timers do not -- and must change in at least
    one window.  The full trajectory is printed rather than a single filtered
    verdict: if one opcode deploys and another does not, that disagreement is
    the finding, not something to hide.
    """
    undeployed = [pre for _, pre, _ in WINDOWS if pre in samples]
    deployed = [post for _, _, post in WINDOWS if post in samples]
    if not undeployed or not deployed:
        print("FIELDDIFF_NO_DATA samples=%s" % sorted(samples), flush=True)
        return []
    offs = sorted(set.intersection(*[set(s) for s in samples.values()]))
    order = [k for _, pre, post in WINDOWS for k in (pre, post) if k in samples]
    lines = ["FIELDDIFF_OFFSETS %d sampled, %d complete" % (span // 4, len(offs))]
    # A deploy is a transient state: the flag word must flip when the order
    # lands and flip back when the unit walks.  Printing every changed word's
    # full trajectory is the only way to tell that signature from drift, so the
    # candidate filter is a summary, not the evidence.
    changed = {}
    for label, pre, post in WINDOWS:
        if pre not in samples or post not in samples:
            continue
        raw = [o for o in offs if samples[pre][o] != samples[post][o]]
        lines.append("FIELDDIFF_%s changed=%d" % (label.upper(), len(raw)))
        for o in raw:
            changed.setdefault(o, []).append(label)
    for o in sorted(changed)[:80]:
        lines.append("FIELDDIFF_TRACE off=%#x win=%s %s"
                     % (o, ",".join(changed[o]),
                        " ".join("%s=%s" % (k, samples[k][o]) for k in order)))
    # Group the samples by the deploy state they actually show.  A "pre" window
    # is not necessarily undeployed: a deploy in an earlier window persists, and
    # reading those samples as an undeployed baseline hides the real flag.
    known = all(SEQ_OFF in samples[k] for k in order)
    if known:
        dep = [k for k in order if samples[k][SEQ_OFF] in DEPLOYED_SEQS]
        und = [k for k in order if k not in dep]
        lines.append("FIELDDIFF_STATE %s" % " ".join(
            "%s=%d(%s)" % (k, samples[k][SEQ_OFF],
                           "dep" if k in dep else "und") for k in order))
    else:
        dep, und = [k for k in order if k in deployed], \
                   [k for k in order if k in undeployed]
    cand = []
    if dep and und:
        cand = [o for o in offs
                if len({samples[k][o] for k in und}) == 1
                and len({samples[k][o] for k in dep}) == 1
                and samples[und[0]][o] != samples[dep[0]][o]]
    lines.append("FIELDDIFF_CANDIDATES n=%d offs=%s"
                 % (len(set(cand)), [hex(o) for o in sorted(set(cand))][:60]))
    for line in lines:
        print(line, flush=True)
    return sorted(set(cand))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env4")
    ap.add_argument("--units", type=int, default=8)
    ap.add_argument("--ai-players", type=int, default=1)
    ap.add_argument("--ai-difficulty", type=int, default=0)
    ap.add_argument("--handicap", type=int, default=0)
    ap.add_argument("--frame-skip", type=int, default=10)
    ap.add_argument("--opening-timeout", type=float, default=300.0)
    ap.add_argument("--settle-steps", type=int, default=60,
                    help="env steps to wait for the deploy state to settle")
    ap.add_argument("--span", type=int, default=0x700,
                    help="object bytes to dump (InfantryClass is 0x6F0)")
    ap.add_argument("--samples-json", default=str(AI / "runs" / "fielddiff.samples.json"),
                    help="raw samples are rewritten here after every window, so a "
                         "wedged engine cannot cost the whole match")
    ap.add_argument("--analyze-only", default=None, metavar="JSON",
                    help="skip the match and analyse a dumped samples file")
    ap.add_argument("--allow-try-to-deploy", action="store_true",
                    help="also probe opcode 4 (DeployObject).  Called raw on a GI "
                         "it froze the game thread (2026-10-21); the DLL now gates "
                         "it behind HasDeployFlags, but keep it off unless the "
                         "gated path is what is being tested")
    ap.add_argument("--no-cleanup", action="store_true")
    args = ap.parse_args()

    if args.analyze_only:
        with open(args.analyze_only, encoding="utf-8") as fh:
            dumped = json.load(fh)
        samples = {k: {int(off): v for off, v in words.items()}
                   for k, words in dumped["samples"].items()}
        analyze(samples, dumped.get("span", args.span))
        return 0

    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    # Keep a pristine sidecar: a killed run never reaches the restore in
    # `finally`, and the next run would otherwise treat the modified scenario as
    # the original (that is exactly how env4's AIDifficulty=2 got lost on
    # 2026-10-21).
    pristine = inst / "spawn.ini.orig"
    if pristine.exists():
        original = pristine.read_text(encoding="latin-1")
        if spawn.read_text(encoding="latin-1") != original:
            print("FIELDDIFF_SPAWN_RECOVERED_FROM_SIDECAR", flush=True)
    else:
        original = spawn.read_text(encoding="latin-1")
        pristine.write_text(original, encoding="latin-1")
        print("FIELDDIFF_SPAWN_SIDECAR_WRITTEN %s" % pristine, flush=True)
    scenario = set_units(original, args.units)
    scenario = set_key(scenario, "AIPlayers", str(args.ai_players))
    scenario = set_key(scenario, "AIDifficulty", str(args.ai_difficulty))
    scenario = set_handicap(scenario, args.handicap)
    spawn.write_text(scenario, encoding="latin-1")

    env = None
    try:
        env = RA2Env(port=port, game_dir=str(inst), frame_skip=args.frame_skip,
                     poll_frequency=5, move_cooldown=4, max_steps=10 ** 6)
        env.build_goals = ["Power Plant", "Barracks", "Ore Refinery",
                           "War Factory"]
        env.reset()
        print("FIELDDIFF_START instance=%s port=%d span=%#x"
              % (args.instance, port, args.span), flush=True)
        ok, steps, info = run_opening(env, args.opening_timeout)
        print("FIELDDIFF_OPENING ok=%d steps=%d frame=%s"
              % (int(ok), steps, info.get("frame")), flush=True)
        if not ok:
            return 2

        bundle = build_bundle(
            env, deployable_names=sorted(Capabilities.load().deploy_names()))
        base, items = bundle["base"], bundle["items"]
        names = {int(it.pointer_self): it.name for it in items.values()}
        kinds = {int(it.pointer_self): int(it.kind) for it in items.values()}

        # A dead or in-limbo target makes every later probe meaningless, so
        # insist on a live, on-map foot soldier with real health.
        want_inf = int(QueueKind.INFANTRY)
        ptr, slot, row = None, None, None
        deadline = time.time() + 240.0
        while ptr is None and time.time() < deadline:
            base.observe()
            for cand in base._deploy_slots:
                r = base._objects[cand]
                if kinds.get(int(r[1])) != want_inf:
                    continue
                live = object_row(env.fs, int(r[0]))
                if live and live["on_map"] and live["health"] > 0:
                    ptr, slot, row = int(r[0]), int(cand), live
                    break
            if ptr is None:
                env.step(int(Action.NOOP))
        if ptr is None:
            print("FIELDDIFF_NO_LIVE_INFANTRY deployable=%d"
                  % len(base._deploy_slots), flush=True)
            return 3
        print("FIELDDIFF_TARGET slot=%d name=%s ptr=%#x row=%s"
              % (slot, names.get(int(row["type"]), "?"), ptr, row), flush=True)

        ring = Ring(env)
        alive = [True]          # set False once the match ends; keeps collected data

        def settle(n):
            try:
                before = (env.fs.read() or {}).get("frame")
            except Exception:                        # noqa: BLE001
                before = None
            for _ in range(n):
                _, _, term, trunc, _ = env.step(int(Action.NOOP))
                if term or trunc:
                    alive[0] = False
                    print("FIELDDIFF_TERMINAL term=%d trunc=%d"
                          % (int(bool(term)), int(bool(trunc))), flush=True)
                    return
            try:
                after = (env.fs.read() or {}).get("frame")
            except Exception:                        # noqa: BLE001
                after = None
            # No frame progress over a whole settle window means the last order
            # wedged the game thread (opcode 4 did exactly that on 2026-10-21).
            # Stop rather than spend the rest of the match on timeouts.
            if before is not None and after is not None \
                    and int(before) == int(after):
                alive[0] = False
                print("FIELDDIFF_ENGINE_STALLED frame=%s after last order, "
                      "keeping %d samples" % (after, len(samples)), flush=True)

        def report(op, seq):
            state = env.fs.command_state(seq)
            print("FIELDDIFF_ORDER op=%s seq=%s state=%s code=%s"
                  % (op, seq, state.get("state"), state.get("code")), flush=True)

        def order(op, xyz=None):
            if not alive[0]:
                return
            if xyz is None:
                report(op, env.fs.enqueue_unit_order(op, [ptr],
                                                     has_coordinates=False))
            else:
                x, y, z = xyz
                report(op, env.fs.enqueue_unit_order(op, [ptr], x=x, y=y, z=z,
                                                     has_coordinates=True))

        def order_mission(mission, xyz):
            if not alive[0]:
                return
            x, y, z = xyz
            report("mission=%d" % mission,
                   env.fs.enqueue_unit_mission(mission, [ptr], x=x, y=y, z=z,
                                               has_coordinates=True))

        cell = base._object_cell(slot)
        target = base._nearest_passable(cell) or cell
        move_xyz = base._cell(*target)

        samples = {}

        def dump():
            try:
                with open(args.samples_json, "w", encoding="utf-8") as fh:
                    json.dump({"span": args.span, "ptr": ptr, "target": row,
                               "samples": samples}, fh)
            except OSError as exc:
                print("FIELDDIFF_DUMP_FAILED %s" % exc, flush=True)

        def sample(label):
            if not alive[0]:
                return
            words = ring.words(ptr, args.span)
            missing = sum(1 for v in words.values() if v is None)
            if missing == len(words):
                # Nothing drained: storing this would make every word look like
                # a flip.  Drop the window and say so.
                print("FIELDDIFF_SAMPLE %s INVALID no probe returned" % label,
                      flush=True)
                return
            samples[label] = words
            print("FIELDDIFF_SAMPLE %s ctx=%s none_words=%d"
                  % (label, ring.context(ptr), missing), flush=True)
            dump()

        sample("A0")
        order(NATIVE_DEPLOY)
        settle(args.settle_steps)
        sample("B0")

        order(NATIVE_MOVE, move_xyz)
        settle(args.settle_steps)
        sample("A1")

        if args.allow_try_to_deploy:
            order(NATIVE_TRY_TO_DEPLOY)
            settle(args.settle_steps)
            sample("B1")

        order(NATIVE_MOVE, move_xyz)
        settle(args.settle_steps)
        sample("A2")

        order_mission(MISSION_GUARD, move_xyz)
        settle(args.settle_steps)
        sample("B2")

        analyze(samples, args.span)
        return 0
    except Exception:                                # noqa: BLE001
        traceback.print_exc()
        return 1
    finally:
        if env is not None and not args.no_cleanup:
            try:
                env.close()
            except Exception:
                pass
        if not args.no_cleanup:
            try:
                spawn.write_text(original, encoding="latin-1")
                print("FIELDDIFF_SPAWN_RESTORED", flush=True)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
