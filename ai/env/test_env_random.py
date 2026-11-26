"""Random-agent stress test for RA2Env: reset + N random steps + episode end.

Goal: verify the environment survives arbitrary actions (including invalid
ones, which must be masked) without crashing the game or the host process.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.ra2_env import RA2Env      # noqa: E402


def main() -> int:
    env = RA2Env(max_steps=25)
    try:
        obs, info = env.reset()
        print(f"[reset] grid={obs['grid'].shape} global={obs['global'].shape} info={info}")
        print("[reset] action mask:", list(env.action_masks()))
        total = 0.0
        for i in range(25):
            a = int(env.action_space.sample())
            obs, reward, terminated, truncated, info = env.step(a)
            total += reward
            print(f"[step {i:02d}] a={a:<2} r={reward:+.3f} "
                  f"done={terminated or truncated} msg={info.get('msg','')[:40]} "
                  f"frame={info.get('frame')}")
            if terminated or truncated:
                print(f"[end] episode finished at step {i}, total reward={total:.3f}")
                break
        print("STRESS TEST PASSED (no crash)")
        return 0
    except Exception as e:
        print("STRESS TEST FAILED:", type(e).__name__, e)
        return 1
    finally:
        env.close()


if __name__ == "__main__":
    sys.exit(main())
