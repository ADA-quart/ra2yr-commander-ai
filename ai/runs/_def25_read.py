"""Mechanical read for round 25 / 25.1 / 26 defense arms.

Reads runs/<prefix>_<inst>.out.log and prints, per arm: verdict + end step, every
defense type ever built, peak army, power min/negatives, the first step at which
each defense appears vs first air/armor sighting, and the round-26 posture
numbers: `down` peak/first (with a raider inside the ring), the longest dug-in
run, and the closest gap ever measured between two Prism Cannons.
"""
import re
import sys

DEFS = ("Allied Pill Box", "Allied Prism Cannon", "Allied Patriot Missile",
        "Soviet Sentry Gun", "Soviet Flak Cannon", "Soviet Tesla Coil")
AIR = ("kirov", "hind", "blackhawk", "rocket", "seeker", "hornet")
ARMOR = ("tank", "apocalypse", "tesla_tank", "ifv", "mcv")
PREFIX = sys.argv[1] if len(sys.argv) > 1 else "def25"


def defs_at(line):
    return {d for d in DEFS if "'%s'" % d in line}


def main():
    print("--- #303-308 reads")
    for inst in ("env1", "env3", "env2", "env5"):
        try:
            text = open("runs/%s_%s.out.log" % (PREFIX, inst),
                        errors="replace").read().splitlines()
        except OSError:
            continue
        peak = 0
        power = []
        first_def = {}
        air_seen = None
        armor_seen = None
        seen_defs = set()
        last_bld = []
        down_peak = 0
        aa_mob_peak = 0
        down_first = None
        down_near = None
        run = run_max = 0
        nofoe = nofoe_max = 0
        prism_min = None
        prism_samples = 0
        deploy_presses = 0
        for line in text:
            if line.startswith("DAGGER_DEF "):
                m = dict(re.findall(r"(\w+)=(\S+)", line))
                step = int(m.get("step", 0) or 0)
                peak = max(peak, int(m.get("army") or 0))
                foe = m.get("foe", "").lower()
                if air_seen is None and any(k in foe for k in AIR):
                    air_seen = step
                if armor_seen is None and any(k in foe for k in ARMOR):
                    armor_seen = step
                down = int(m.get("down") or 0)
                down_peak = max(down_peak, down)
                aa_mob_peak = max(aa_mob_peak,
                                  int(m.get("aamob") or 0))
                # The posture fires while a raider is inside BASE_THREAT_CELLS
                # (16), so "foe near" is d_enemy_min <= 16, not the old 12-cell
                # `enemy_near` counter; a 13-15 cell raider legitimately holds
                # the squad down.  2026-10-24 amendment, made before wave B.
                gap16 = m.get("d_enemy_min")
                try:
                    gap16 = float(gap16)
                except (TypeError, ValueError):
                    gap16 = 1e9
                near = gap16 <= 16.0 or int(m.get("enemy_near") or 0) > 0
                if down:
                    if down_first is None:
                        down_first = step
                    if near and down_near is None:
                        down_near = step
                    run += 1
                    run_max = max(run_max, run)
                    if not near:
                        nofoe += 1
                        nofoe_max = max(nofoe_max, nofoe)
                else:
                    run = nofoe = 0
                gap = m.get("prism_d")
                if gap not in (None, "-1"):
                    prism_samples += 1
                    prism_min = (float(gap) if prism_min is None
                                 else min(prism_min, float(gap)))
            elif line.startswith("DAGGER_DEPLOY "):
                deploy_presses += 1
            elif line.startswith("DAGGER_PROD "):
                m = re.search(r"step=(\d+)", line)
                step = int(m.group(1)) if m else 0
                p = re.search(r"pwr=(-?\d+)", line)
                if p:
                    power.append(int(p.group(1)))
                here = defs_at(line)
                last_bld = re.findall(r"'([^']*)'", line)
                for d in here:
                    seen_defs.add(d)
                    first_def.setdefault(d, step)
        term = [l for l in text if l.startswith("DAGGER_TERMINAL")]
        verdict = re.search(r"verdict=(\w+)", term[-1]).group(1) if term else "-"
        step = re.search(r"step=(\d+)", term[-1]).group(1) if term else "-"
        built = [d for d in DEFS if d in last_bld]

        def def_lag(kind, seen, name):
            if seen is None:
                return "%s=no-sight" % kind
            at = first_def.get(name)
            if at is None:
                return "%s@%d->never" % (kind, seen)
            return "%s@%d->%s@%d(d%+d)" % (kind, seen, name.split()[-1], at,
                                           at - seen)

        print("%s verdict=%s end=%s table_defs=%s peak_army=%d pwr_min=%s "
              "pwr_neg=%d/%d standing=%s"
              % (inst, verdict, step, sorted(seen_defs) or "-", peak,
                 min(power, default="-"), sum(1 for v in power if v < 0),
                 len(power), built or "-"))
        print("   down_peak=%d down_first=%s down_near=%s down_run=%d(samples) "
              "nofoe_run=%d deploy_press=%d aa_mob_max=%d "
              "prism_chain_min=%s prism_samples=%d"
              % (down_peak, down_first if down_first is not None else "-",
                 down_near if down_near is not None else "-", run_max,
                 nofoe_max, deploy_presses, aa_mob_peak,
                 prism_min if prism_min is not None else "-", prism_samples))
        air_lag = def_lag("air", air_seen, "Allied Patriot Missile")
        armor_lag = def_lag("armor", armor_seen, "Allied Prism Cannon")
        print("   %s | %s | pill_first=%s prism_first=%s patriot_first=%s"
              % (air_lag, armor_lag,
                 first_def.get("Allied Pill Box", "-"),
                 first_def.get("Allied Prism Cannon", "-"),
                 first_def.get("Allied Patriot Missile", "-")))


if __name__ == "__main__":
    main()
