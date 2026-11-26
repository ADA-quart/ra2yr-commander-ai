"""Itemize which ai/runs round artifacts a cleanup would remove.

Only .npz / .out.log files at the top level are candidates.  Corpora and every
non-artifact file are protected, so a run of this script cannot take a labeled
dataset with it.

    python runs/_cleanup.py          # dry run
    python runs/_cleanup.py --apply  # delete the listed files
"""
import argparse
import datetime as dt
import os
import re
import sys

RUNS = os.path.dirname(os.path.abspath(__file__))
KEEP_ROUNDS = 5

# Corpus / merge inputs: never artifacts of a single verification round.
PROTECT = [
    r"^commander_bc\d",          # merged BC corpora (bc2/bc3/bc3c/bc5)
    r"^commander_v2_.*merged",   # pilot/r1/r2 merges
    r"^dagger_bc\d+",            # raw bc1-bc5 collection dumps (re-merge source)
    r"^dagger_pilot",
    r"^p0_pilot",                # pilot eval evidence, kept: costs nothing, proves a lot
    r"^ppo_v2_pilot",
    r"^p\d+_d\d+",               # pilot/ablation seeds feeding the merges
    r"^bc\d+ev",
    r"^_",                       # probe / A-B result files paired with _*.py readers
    r"^abl_",
]

GROUP = re.compile(r"^(?P<g>.+?)(?:_env\d+)?(?:_ep\d+)?(?:_\d+)?$")


def group_of(name: str) -> str:
    stem = os.path.splitext(name)[0]
    if stem.endswith(".out"):
        stem = stem[:-4]
    m = GROUP.match(stem)
    return (m.group("g") if m else stem) or stem


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    files = []
    for entry in os.scandir(RUNS):
        if not entry.is_file():
            continue
        ext = os.path.splitext(entry.name)[1].lower()
        if entry.name.lower().endswith(".out.log"):
            ext = ".out.log"
        if ext not in (".npz", ".out.log"):
            continue
        st = entry.stat()
        files.append((entry.name, ext, st.st_size, st.st_mtime,
                      group_of(entry.name)))

    protected = [f for f in files
                 if any(re.match(p, f[4]) for p in PROTECT)]
    candidates = [f for f in files if f not in protected]

    recency = {}
    for name, ext, size, mtime, grp in candidates:
        recency[grp] = max(recency.get(grp, 0.0), mtime)
    ranked = sorted(recency.items(), key=lambda kv: -kv[1])
    keep_groups = {g for g, _ in ranked[:KEEP_ROUNDS]}

    keep = [f for f in candidates if f[4] in keep_groups]
    drop = [f for f in candidates if f[4] not in keep_groups]

    def total(items):
        return sum(f[2] for f in items) / 1048576.0

    print("newest %d round groups kept: %s" % (
        KEEP_ROUNDS, ", ".join(
            "%s (%s)" % (g, dt.datetime.fromtimestamp(t).strftime("%m-%d %H:%M"))
            for g, t in ranked[:KEEP_ROUNDS])))
    print("candidate files : %d" % len(candidates))
    print("  kept (recent) : %d  %.0f MB" % (len(keep), total(keep)))
    print("  DROP (old)    : %d  %.0f MB" % (len(drop), total(drop)))
    print("protected corpora: %d  %.0f MB" % (len(protected), total(protected)))

    by_group = {}
    for name, ext, size, mtime, grp in drop:
        e = by_group.setdefault(grp, [0, 0.0])
        e[0] += 1
        e[1] += size / 1048576.0
    print("\ndrop list (group, files, MB):")
    for grp, (n, mb) in sorted(by_group.items(), key=lambda kv: -kv[1][1]):
        print("  %-28s %4d  %6.0f" % (grp, n, mb))

    if not args.apply:
        print("\nDRY RUN only.  pass --apply to delete.")
        return 0

    freed = 0
    errors = 0
    for name, ext, size, mtime, grp in drop:
        try:
            os.remove(os.path.join(RUNS, name))
            freed += size
        except OSError as exc:
            errors += 1
            print("SKIP %s: %s" % (name, exc), file=sys.stderr)
    print("applied: removed %d files, freed %.0f MB, skipped %d"
          % (len(drop) - errors, freed / 1048576.0, errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
