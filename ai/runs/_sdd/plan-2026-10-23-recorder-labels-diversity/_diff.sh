#!/usr/bin/env bash
# Review packages without git.  C:\Projects\hsjj is not a repository, so
# `scripts/review-package` cannot run; this snapshots the files a task touches
# before it starts and diffs them against the working tree afterwards.
#
#   _diff.sh snap N rel/path [rel/path...]     before the implementer runs
#                                              (refuses to overwrite a snapshot)
#   _diff.sh pkg  N rel/path [rel/path...]     -> task-N-package.md
set -euo pipefail
W="$(cd "$(dirname "$0")" && pwd)"
AI="C:/Projects/hsjj/ai"

cmd=${1:-}
n=${2:-}
[ -n "$cmd" ] && [ -n "$n" ] || { echo "usage: _diff.sh snap|pkg N path..." >&2; exit 2; }
shift 2
[ $# -ge 1 ] || { echo "no paths given" >&2; exit 2; }

_tag() { echo "$1" | tr '/' '#'; }

case "$cmd" in
  snap)
    mkdir -p "$W/snap/t$n"
    # Never overwrite an existing snapshot.  Re-running `snap` after editing
    # replaces the BASE image, which is exactly what cost a reviewer the Task 5b
    # diff (the review had to be done whole-file).  Check every target first,
    # then copy nothing or copy everything -- all-or-nothing.
    dup=""
    for f in "$@"; do
      if [ -f "$AI/$f" ]; then
        s="$W/snap/t$n/$(_tag "$f")"
        if [ -e "$s" ]; then dup="$dup $f"; fi
      fi
    done
    if [ -n "$dup" ]; then
      echo "SNAP-REFUSED task=$n snapshot already exists for:$dup (nothing copied)" >&2
      exit 1
    fi
    for f in "$@"; do
      if [ -f "$AI/$f" ]; then cp "$AI/$f" "$W/snap/t$n/$(_tag "$f")";
      else echo "NEW (no before-image): $f"; fi
    done
    echo "SNAP task=$n files=$#"
    ;;
  pkg)
    out="$W/task-$n-package.md"
    {
      echo "# Review package - Task $n (snapshot diff, no git)"
      echo
      echo "## Files in scope"
      for f in "$@"; do echo "- $f"; done
      echo
      echo "## Diff (unified, with context)"
      echo
      echo '```diff'
      for f in "$@"; do
        s="$W/snap/t$n/$(_tag "$f")"
        if [ -f "$AI/$f" ]; then
          if [ -f "$s" ]; then
            diff -u --label "a/$f" --label "b/$f" "$s" "$AI/$f" || true
          else
            diff -u --label "a/$f" --label "b/$f" /dev/null "$AI/$f" || true
          fi
        else
          echo "(missing after: $f)"
        fi
      done
      echo '```'
    } > "$out"
    echo "$out"
    ;;
  *)
    echo "unknown command: $cmd" >&2
    exit 2
    ;;
esac
