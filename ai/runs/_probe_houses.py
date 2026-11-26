"""Measurement only: dump house rows (money/flags) from the DLL fast-state."""
import argparse
import json
import sys
import time

sys.path.insert(0, r"C:\Projects\hsjj\ai\env")
from faststate import FastState


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--open-timeout", type=float, default=120.0)
    ap.add_argument("--samples", type=int, default=40)
    a = ap.parse_args()

    fs = FastState(a.port)
    if not fs.open(a.open_timeout):
        print("NO_SHM port=%d" % a.port, flush=True)
        return 1
    t0 = time.time()
    got = 0
    with open(a.out, "w") as fh:
        while time.time() - t0 < a.timeout and got < a.samples:
            m = fs.meta()
            if not m or not m["n_houses"]:
                time.sleep(0.2)
                continue
            snap = fs.read()
            if snap is None:
                time.sleep(0.2)
                continue
            hs = snap["houses"]
            row = {
                "frame": int(m["frame"]),
                "houses": [
                    {
                        "i": i,
                        "self": int(hs[i, 0]),
                        "money": int(hs[i, 1]),
                        "flags": int(hs[i, 4]),
                    }
                    for i in range(len(hs))
                ],
            }
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            got += 1
            time.sleep(0.5)
    fs.close()
    print("PROBE_DONE port=%d samples=%d" % (a.port, got), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
