"""Offline hygiene tests for the DAgger recorder's dead-label filter.

`runs/commander_bc3.npz` has NOOP legal in 4090/4090 rows and zero NOOP labels,
because a held NOOP answers the engine with zero commands and the recorder threw
away every zero-command label.  A policy trained on that file cannot idle, which
is what arm P of P7 measured (NOOP 0/1433, ATTACK 1050 into a 0-unit army).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.commander_contract import CommandMode  # noqa: E402
from env.dagger_commander import is_dead_label  # noqa: E402


def main() -> int:
    noop = int(CommandMode.NOOP)
    checks = [
        # The waiting decision is legal and the teacher holds it ~40-60% of
        # decisions; zero commands is its correct effect, not a dead button.
        ("noop-zero-commands-kept",
         is_dead_label(True, True, 0, noop), False),
        ("attack-zero-commands-dropped",
         is_dead_label(True, True, 0, int(CommandMode.ATTACK)), True),
        ("build-zero-commands-dropped",
         is_dead_label(True, True, 0, int(CommandMode.BUILD)), True),
        ("produce-zero-commands-dropped",
         is_dead_label(True, True, 0, int(CommandMode.PRODUCE)), True),
        # Any label the engine actually took is kept, whatever the mode.
        ("attack-with-commands-kept",
         is_dead_label(True, True, 1, int(CommandMode.ATTACK)), False),
        ("noop-with-commands-kept",
         is_dead_label(True, True, 1, noop), False),
        # Only the teacher's own presses are judged; learner states stay in the
        # set even when the mix executed a zero-command action.
        ("executed-by-learner-kept",
         is_dead_label(True, False, 0, int(CommandMode.ATTACK)), False),
        ("no-teacher-label-kept",
         is_dead_label(False, True, 0, int(CommandMode.ATTACK)), False),
    ]
    failed = [name for name, got, want in checks if got != want]
    for name, got, want in checks:
        print("TEST_DAGGER_LABEL %-30s got=%s want=%s %s"
              % (name, bool(got), want, "ok" if got == want else "FAIL"))
    if failed:
        print("TEST_DAGGER_LABEL_FAIL %s" % failed)
        return 1
    print("TEST_DAGGER_LABEL_OK n=%d" % len(checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
