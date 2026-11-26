"""Preflight/lock for one farm instance.

Two drivers on the same instance is not a slowdown, it is a broken measurement:
the second launch's game takes over the instance's tunnel, the first run's
opening never completes, and both arms write into the same log.  This helper
refuses to proceed when anything is already alive for the instance, and can
also clean up a run that was killed hard (SIGKILL skips the harness's
`finally`, so spawn.ini and the tunnel survive).

Usage:
    python runs/_instance_guard.py --instance env127            # preflight, exit 1 if busy
    python runs/_instance_guard.py --instance env127 --clean     # kill leftovers from a dead driver
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import psutil

AI = Path(__file__).resolve().parents[1]
INST_ROOT = AI / "instances"

# Anything that means "a match is already being driven somewhere on this farm".
# The single-instance harness hardcodes env127 and never names it in argv, so an
# unscoped harness is treated as busy for EVERY instance: an unrelated run still
# steals the relay.  A multi-instance collection batch does name its instance
# (`dagger_commander.py --instance env2`), and there the scan must be scoped --
# otherwise the arms of one legitimate 4-instance batch each see the others as a
# conflict and the batch self-blocks (it did: env2/3/5 all died at ep2 GUARD_BUSY
# while env1 kept collecting).
HARNESS_MARKERS = ("eval_commander_v2_harness", "dagger_commander",
                   "eval_commander_v2", "_catalog_dump")

_INSTANCE_ARG = re.compile(r"--instance[= ]+([A-Za-z0-9_.-]+)")


def harness_instance(cmd: str) -> str | None:
    """Which instance a live harness declares, or None when it declares none."""
    match = _INSTANCE_ARG.search(cmd)
    return match.group(1).lower() if match else None


def tunnel_port(inst_dir: Path) -> str | None:
    """Read [Tunnel] Port from spawn.ini (CRLF + latin-1, so split on =)."""
    spawn = inst_dir / "spawn.ini"
    if not spawn.exists():
        return None
    text = spawn.read_bytes().decode("latin-1").replace("\r", "")
    section = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line.strip("[]").lower()
        elif section == "tunnel" and line.lower().startswith("port="):
            return line.split("=", 1)[1].strip()
    return None


def alive_for(inst_dir: Path) -> list[psutil.Process]:
    port = tunnel_port(inst_dir)
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (p.info.get("name") or "").lower()
            cmd = " ".join(p.info.get("cmdline") or [])
        except Exception:
            continue
        if name == "gamemd-spawn-ra2yrcpp.exe" and \
                str(inst_dir).lower() in cmd.lower():
            out.append(p)
        elif name == "python.exe" and any(m in cmd for m in HARNESS_MARKERS):
            peer = harness_instance(cmd)
            if peer is None or peer == inst_dir.name.lower():
                out.append(p)
        elif name == "python.exe" and "pycncnettunnel.main" in cmd and \
                port and f"--port {port}" in cmd:
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env127")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()
    inst = INST_ROOT / args.instance
    if not inst.is_dir():
        print("GUARD_NO_INSTANCE instance=%s" % args.instance, flush=True)
        return 3
    found = alive_for(inst)
    for p in found:
        try:
            cmd = " ".join(p.cmdline())
        except Exception:
            cmd = "?"
        print("GUARD_ALIVE pid=%d %s" % (p.pid, cmd[:120]), flush=True)
    if not found:
        print("GUARD_FREE instance=%s tunnel=%s"
              % (args.instance, tunnel_port(inst)), flush=True)
        return 0
    if not args.clean:
        print("GUARD_BUSY count=%d (rerun with --clean, or wait)" % len(found),
              flush=True)
        return 1
    for p in found:
        try:
            p.kill()
        except Exception as exc:
            print("GUARD_KILL_FAIL pid=%d %s" % (p.pid, exc), flush=True)
    print("GUARD_CLEANED killed=%d" % len(found), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
