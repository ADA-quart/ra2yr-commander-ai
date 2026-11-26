"""Measure per-step wall-clock cost of RA2Env and print the phase breakdown."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.ra2_env import RA2Env      # noqa: E402


def main() -> int:
    env = RA2Env(max_steps=400)
    try:
        import time as _t
        _t0 = _t.perf_counter()
        env.reset()
        print(f"[timing] reset took {_t.perf_counter() - _t0:.2f}s "
              f"(includes match detection)")
        print("step | timing breakdown")
        _s0 = _t.perf_counter()
        for i in range(260):
            a = int(env.action_space.sample())
            _, r, term, trunc, info = env.step(a)
            if i == 0:
                print(f"[timing] first step (deploy MCV) took "
                      f"{_t.perf_counter() - _s0:.2f}s")
            op = info.get("opening")
            if op or i % 20 == 0:
                print(f"{i:>4} | opening={op} r={r:+.3f} "
                      f"msg={info.get('msg','')}")
            if term or trunc:
                print("episode ended at", i)
                break
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
