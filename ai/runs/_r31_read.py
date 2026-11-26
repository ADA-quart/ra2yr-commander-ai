"""Pre-registered read for round 31 (reachability blacklist).

U1  env3 log has DAGGER_UNREACH (the gate fired)
U2  treat arm: any bld=1 target loses >= 200 hp, or enemy_bld_hp drops >= 200
    from its peak  (building damage actually landed)
U3  attribution only: verdict / end step / peak army, treat vs control
"""
import re
import sys
import glob

RUN = sys.argv[1] if len(sys.argv) > 1 else "r31a"


def main():
    for path in sorted(glob.glob("runs/%s_env*.out.log" % RUN)):
        inst = path.split("_")[-1].split(".")[0]
        text = open(path, errors="replace").read().splitlines()
        peak_army = 0
        bld_peak = None
        bld_drop = 0
        hp_at = {}          # cell -> first hp seen on a bld=1 attack
        hp_min = {}         # cell -> lowest hp seen on that cell
        strikes = []
        unreach = []
        atk = 0
        for line in text:
            if line.startswith("DAGGER_DEF "):
                m = dict(re.findall(r"(\w+)=(\S+)", line))
                peak_army = max(peak_army, int(m.get("army") or 0))
                hp = m.get("enemy_bld_hp")
                if hp is not None:
                    hp = int(hp)
                    if bld_peak is None or hp > bld_peak:
                        bld_peak = hp
                    else:
                        bld_drop = max(bld_drop, bld_peak - hp)
            elif line.startswith("DAGGER_ATK "):
                atk += 1
                m = dict(re.findall(r"(\w+)=(\S+)", line))
                strike = int(m.get("strike") or -1)
                if strike >= 0:
                    strikes.append(strike)
                if m.get("bld") == "1":
                    hp = int(m.get("hp") or 0)
                    # The printed slot slides; use the target cell as identity.
                    key = m.get("cell")
                    hp_at.setdefault(key, hp)
                    hp_min[key] = min(hp_min.get(key, hp), hp)
            elif line.startswith("DAGGER_UNREACH"):
                unreach.append(line.strip())
        term = [l for l in text if l.startswith("DAGGER_TERMINAL")]
        verdict = re.search(r"verdict=(\w+)", term[-1]).group(1) if term else "-"
        end = re.search(r"step=(\d+)", term[-1]).group(1) if term else "-"
        drops = {k: hp_at[k] - hp_min[k] for k in hp_at}
        best_drop = max(drops.values()) if drops else 0
        held = [s for s in strikes if s >= 0]
        switches = sum(1 for a, b in zip(held, held[1:]) if a != b)
        u1 = "PASS" if unreach else "FAIL"
        u2 = "PASS" if (best_drop >= 200 or bld_drop >= 200) else "FAIL"
        print("%s verdict=%s end=%s peak_army=%d" % (inst, verdict, end,
                                                     peak_army))
        print("   U1=%s unreach_samples=%d first=%s"
              % (u1, len(unreach), unreach[0] if unreach else "-"))
        print("   U2=%s best_bld_hp_drop=%d enemy_bld_hp peak=%s drop_from_peak=%d"
              % (u2, best_drop, bld_peak, bld_drop))
        print("   attacks=%d strike_switches=%d bld_targets=%d"
              % (atk, switches, len(hp_at)))


if __name__ == "__main__":
    main()
