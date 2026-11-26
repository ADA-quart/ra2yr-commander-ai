"""Mechanical read for round 29: did any arm damage an enemy building?

Pre-registered before the batch:
  A1 any arm: enemy_bld_hp drops >= 200 from its peak, and a DAGGER_ATK line
     tracks a fixed cell whose hp falls (buildings do not move, so a falling
     hp at one slot/cell is a landed hit; the ATK log carries no type).
  A2 base conversion / terrain deploy: if bld ever sits at 0 with the match
     still running, it returns >= 1 within 600 decisions, and any rescue work
     shows up as move-rescue-base / deploy-rescue-base in the reason tally.
"""
import re
import sys

import numpy as np

PREFIX = sys.argv[1] if len(sys.argv) > 1 else "r29a"
INSTS = ("env2", "env3", "env5")


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def reasons(line):
    out = {}
    body = line.split("DAGGER_REASONS", 1)[1]
    for name, count in re.findall(r"([\w-]+)=(\d+)", body):
        out[name] = int(count)
    return out


def main():
    print("--- #333-338 round-29 reads (pocket = what can shoot)")
    for inst in INSTS:
        try:
            text = open("runs/%s_%s.out.log" % (PREFIX, inst),
                        errors="replace").read().splitlines()
        except OSError:
            continue
        bld = []          # (step, buildings, enemy_bld_hp)
        atk = {}          # (slot, cell) -> [(step, hp)]
        tally = {}
        rescue = {}
        peak_army = 0
        for line in text:
            if line.startswith("DAGGER_DEF "):
                m = kv(line)
                try:
                    bld.append((int(m["step"]), int(m.get("bld", 0)),
                                int(m.get("enemy_bld_hp", 0))))
                except (KeyError, ValueError):
                    pass
                peak_army = max(peak_army, int(m.get("army") or 0))
            elif line.startswith("DAGGER_ATK "):
                m = kv(line)
                try:
                    hit = (int(m["slot"]), m["cell"])
                    atk.setdefault(hit, []).append(
                        (int(m["step"]), int(float(m["hp"])),
                         int(m.get("bld", -1))))
                except (KeyError, ValueError):
                    pass
            elif line.startswith("DAGGER_REASONS"):
                tally = reasons(line)
            elif line.startswith("DAGGER_RESCUE"):
                rescue = kv(line)
        term = [l for l in text if l.startswith("DAGGER_TERMINAL")]
        if term:
            t = kv(term[-1])
            verdict, end = t.get("verdict", "-"), t.get("step", "-")
        else:
            verdict, end = "-", "-"
        hp = [(s, h) for s, _b, h in bld if h > 0]
        if hp:
            pk_step, pk = max(hp, key=lambda r: r[1])
            after = [(s, h) for s, h in hp if s >= pk_step]
            low_step, low = min(after, key=lambda r: r[1])
            drop = pk - low
            hp_txt = "peak=%d@%d min_after=%d@%d drop=%d" % (
                pk, pk_step, low, low_step, drop)
        else:
            pk_step = low_step = -1
            drop = 0
            hp_txt = "no enemy_bld_hp samples"
        bld_series = [b for _s, b, _h in bld]
        bld_zero = [s for s, b, _h in bld if b == 0]
        # First non-zero building count after the first zero, if it happens
        # inside 600 decisions (criterion A2).
        recover = "-"
        if bld_zero:
            t0 = bld_zero[0]
            back = [s for s, b, _h in bld if s > t0 and b > 0]
            recover = ("%d(+%d)" % (back[0], back[0] - t0)
                       if back else "never(after %d)" % t0)
        static = []
        for (slot, cell), rows in atk.items():
            if len(rows) < 2:
                continue
            first, last = rows[0][1], rows[-1][1]
            if last < first:
                static.append((slot, cell, len(rows), first, last,
                               rows[-1][2]))
        static.sort(key=lambda r: r[4] - r[3])
        atk_lines = sum(len(v) for v in atk.values())
        bld_lines = sum(1 for rows in atk.values() for r in rows if r[2] == 1)
        bld_declines = [r for r in static if r[5] == 1]
        print("%s verdict=%s end=%s peak_army=%d bld=%s..%s zero_at=%s "
              "recover=%s" % (inst, verdict, end, peak_army,
                              bld_series[0] if bld_series else "-",
                              bld_series[-1] if bld_series else "-",
                              bld_zero[0] if bld_zero else "-", recover))
        print("   enemy_bld_hp %s -> A1_hp=%s"
              % (hp_txt, "PASS" if drop >= 200 else "FAIL"))
        print("   atk_lines=%d distinct=%d bld_atk=%d static_declines=%d "
              "bld_declines=%d %s"
              % (atk_lines, len(atk), bld_lines, len(static),
                 len(bld_declines),
                 ["%s@%s x%d %d->%d" % (s, c, n, a, b)
                  for s, c, n, a, b, _f in static[:4]] or "-"))
        if tally:
            keys = ("attack-visible-target", "attack-field", "attack-raider",
                    "hold-no-target", "scout-visible-map",
                    "move-rescue-base", "deploy-rescue-base",
                    "deploy-posture", "stand-up-deployed")
            print("   reasons " + " ".join(
                "%s=%d" % (k, tally[k]) for k in keys if k in tally))
        else:
            print("   reasons -")
        if rescue:
            print("   rescue " + str(rescue))
        # Target persistence, straight from the recorded labels: the lock arm
        # has to beat r29a's median of two samples per target.
        try:
            z = np.load("runs/%s_%s.npz" % (PREFIX, inst), allow_pickle=False)
            rs, ts = z["reason"], z["label_target_slot"]
        except OSError:
            continue
        runs = []
        last, n, total = None, 0, 0
        for i, r in enumerate(rs):
            if str(r) not in ("dagger:attack-visible-target",
                              "dagger:attack-field", "dagger:attack-raider"):
                continue
            total += 1
            t = int(ts[i])
            if t == last:
                n += 1
            else:
                if last is not None:
                    runs.append(n)
                last, n = t, 1
        if last is not None:
            runs.append(n)
        print("   corpus atk_samples=%d runs=%d med_run=%s max_run=%d"
              % (total, len(runs),
                 ("%.1f" % float(np.median(runs))) if runs else "-",
                 max(runs) if runs else 0))


if __name__ == "__main__":
    main()
