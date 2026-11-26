"""Dump the live item catalog (item_id -> name/kind/cost/pointer) as JSON.

Why this exists: item_id is assigned by enumeration order inside
eval_commander_bc.catalog_from_state, not by any rulesmd index, so the id -> name
link cannot be rebuilt offline. 18 of the 56 ids that appear in commander_bc3c
were recovered from the corpus `reason` column (dagger:<why>:<Item Name>) and all
18 resolve in tensor_rules.full.json; this script is what closes the remaining
38 (mostly enemy/neutral types, which the entity tensor does see). No decisions
are taken and no labels are written, so the match only has to reach the lobby --
about two minutes. The ids were measured stable across env1/env2/env3/env5
(identical legal-id sets, same max 558), so one dump serves every corpus.

Run:
  python runs/_catalog_dump.py --instance env1 --out runs/catalog_env1.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

AI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AI))
os.environ.setdefault("RA2YRCPP_POC_SAVELOAD", "serve")
os.environ.setdefault("RA2YRCPP_FASTBRIDGE", "1")
os.environ.setdefault("RA2YRCPP_FASTCMD", "1")

from pyra2yr.manager import Manager  # noqa: E402

from env.eval_commander_bc import catalog_from_state  # noqa: E402
from env.eval_commander_v2 import resolve_instance  # noqa: E402
from env.game_manager import (GameManager, hidden_desktop_startupinfo,  # noqa:
                              kill_by_dir, wait_for_match_async)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", default="env1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()
    inst, port = resolve_instance(args.instance)
    spawn = inst / "spawn.ini"
    original = spawn.read_text(encoding="latin-1")
    gm = GameManager(game_dir=inst, ws_port=port)
    M = None
    try:
        gm.ensure_tunnel()
        proc = subprocess.Popen(
            [str(inst / "gamemd-spawn-ra2yrcpp.exe"), "-SPAWN", "-CD", "-LOG"],
            cwd=str(inst), startupinfo=hidden_desktop_startupinfo(),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("CATALOG_STARTED pid=%s instance=%s port=%d"
              % (proc.pid, args.instance, port), flush=True)
        M = Manager(address="127.0.0.1", port=port)
        M.poll_frequency = 5
        M.start()
        if not await wait_for_match_async(timeout=args.timeout, ws_port=port,
                                          manager=M):
            print("CATALOG_NO_MATCH", flush=True)
            return 2
        items, kinds = catalog_from_state(M.state)
        sc = M.state.sc
        pmap = sc.prerequisite_map if sc.has_initials() else None
        rows = [{
            "item_id": int(it.item_id), "name": str(it.name),
            "kind": int(it.kind), "cost": int(it.cost),
            "array_index": int(it.array_index),
            "pointer_self": int(it.pointer_self), "rtti": int(it.rtti),
            "prerequisites": [int(p) for p in it.prerequisites],
            "forbidden_here": bool(it.forbidden_here),
        } for it in items]
        out = Path(args.out or (AI / "runs" / ("catalog_%s.json" % args.instance)))
        out.write_text(json.dumps({
            "instance": args.instance, "n": len(rows), "items": rows,
            "kinds_by_pointer": {str(k): int(v) for k, v in kinds.items()},
            "prerequisite_groups": ({str(k): [int(x) for x in v]
                                     for k, v in pmap.items()}
                                    if pmap else None),
        }, indent=1, ensure_ascii=False), encoding="utf-8")
        print("CATALOG_DUMP n=%d with_prerequisites=%d groups=%s out=%s"
              % (len(rows), sum(1 for r in rows if r["prerequisites"]),
                 "none" if pmap is None else len(pmap), out), flush=True)
        return 0
    finally:
        try:
            if M is not None:
                await asyncio.wait_for(M.stop(), timeout=5)
        except Exception:
            pass
        spawn.write_text(original, encoding="latin-1")
        kill_by_dir(inst)
        gm.stop_tunnel()
        print("CATALOG_CLEANUP spawn_restored=1", flush=True)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
