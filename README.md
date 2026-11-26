# hsjj — RA2/YR native-engine commander AI (source archive)

Archived 2026-11-26. This repository holds the **source, documentation and experiment scripts**
of a long-running attempt to build a commander AI that plays *Command & Conquer: Red Alert 2 —
Yuri's Revenge* over LAN as a normal player process, on the original engine.

It is archived **as-is, unfinished**. There are no wins against the built-in AI in the final
recorded batches; the honest state and the failing chain are documented in [`ai/STATUS.md`](ai/STATUS.md)
and [`ai/docs/`](ai/docs/).

## What is here

| Path | Contents |
|---|---|
| `ai/env/` | Python environment: gRPC/shared-memory bridge (`faststate`, `fastcmd`), observation + action masks (`fair_observation.py`, `commander_observation.py`), rule teacher (`commander_teacher.py`), DAgger driver (`dagger_commander.py`), offline tests |
| `ai/data/` | Derived rule tables (`capabilities.json`) used by the teacher |
| `ai/docs/` | Design notes, rule reverse-engineering, mechanics tables (defense/repair/placement), handoffs, the frozen goal definition |
| `ai/runs/*.sh`, `ai/runs/*.py` | Batch drivers and log-analysis scripts, one per experiment round |
| `ai/*.py`, `ai/*.ps1` | Launch/probe helpers (`make_spawn_ini.py`, instance probes, window helpers) |
| `agents.md` | Working rules used while running the project (safety, monitoring, verification) |

## What is deliberately **not** here

* The game installation, engine binaries and the 128 per-instance clones (licensed EA assets, ~108 GB).
* `ai/data/rulesmd.ini` and other original game INI/map files (EA assets, ~0.7 MB). Derived tables stay.
* Training artifacts under `ai/runs/` (`.pt`/`.npz`/`.log`/`.png`, ~3.8 GB) and `ai/models/` (~55 MB).
  These remain on the author's machine only.
* The nested OpenRA reference clone (`ai/runs/_ref_openra`).

To run anything you need the original game, `libra2yrcpp.dll` + spawner, and the `ra2ai` conda
environment; none of that is distributable.

## Verified state at archive time

* Native harness works: 4 parallel instances, ~1500 decisions / 4 min, `GameSpeed=1`, fair observation
  and action mask shared between teacher, learner and evaluation.
* The built-in AI always starts with 5x the human's `Credits` (LAN default 10k vs 50k) at every
  `AIDifficulty` — measured 2026-11-09.
* Latest 4000-decision batch: 0/4 wins; every loss ends with `refineries=0`, `own_bld=0`.
  The open hypothesis was refinery survival/rebuild plus a minimum home garrison.
* Target-selection gates (reachability, lock, standoff) were tried and did **not** change outcomes.

## License / provenance

The source code in this repository is released under the [MIT License](LICENSE).
Original game assets (Red Alert 2 / Yuri's Revenge) are not included; game names,
assets and derived game facts remain the property of their respective owners, and
this license grants no rights to them. Provided as-is, without warranty.