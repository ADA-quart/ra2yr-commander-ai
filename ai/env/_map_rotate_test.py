"""P6③: verify per-episode map rotation during in-place training (env127).

Starts ppo_train_multi (serve dll, --inplace) and swaps spawnmap.ini
between arctic_circle (bounds 237) and dry_heat (bounds 121) every 2 min
for ~12 min.  Each in-process restart then loads whichever file is
current; success = the [mapdata] bounds in poc_result.txt alternate.
Restores the original spawnmap.ini at the end.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

AI = Path(r"C:\Projects\hsjj\ai")
INST = AI / "instances" / "env127"
DATA = Path(r"C:\Users\Alpha\.conda\envs\ra2ai\Lib\site-packages\pyra2yr\data")
ARC = DATA / "arctic_circle.map"
DRY = DATA / "dry_heat.map"
SM = INST / "spawnmap.ini"
BAK = INST / "spawnmap.rot.bak"
LOG = AI / "runs" / "native_ppo" / "train_maprot.out.log"
PY = r"C:\Users\Alpha\.conda\envs\ra2ai\python.exe"


def main() -> int:
    if not BAK.exists():
        shutil.copy2(SM, BAK)
    shutil.copy2(ARC, SM)
    env = dict(os.environ, RA2YRCPP_POC_SAVELOAD="serve")
    logf = open(LOG, "w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [PY, "-u", "env\\ppo_train_multi.py", "--instances", "env127",
         "--steps", "32", "--updates", "999", "--episode-max", "300",
         "--inplace", "--tag", "mrot_"],
        cwd=str(AI), stdout=logf, stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW, env=env)
    print("[rot] trainer pid=%d" % proc.pid, flush=True)
    maps = [ARC, DRY]
    t0 = time.time()
    i = 0
    try:
        while time.time() - t0 < 12 * 60:
            time.sleep(120)
            i += 1
            src = maps[i % 2]
            shutil.copy2(src, SM)
            print("[rot] t=%.0fs swap -> %s" % (time.time() - t0, src.name),
                  flush=True)
    finally:
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=20)
        except Exception:
            pass
        os.system("taskkill /F /IM gamemd-spawn-ra2yrcpp.exe >nul 2>&1")
        logf.close()
        shutil.copy2(BAK, SM)
        print("[rot] restored spawnmap; done", flush=True)
    pr = INST / "poc_result.txt"
    lines = [ln for ln in pr.read_text(errors="replace").splitlines()
             if "[mapdata]" in ln]
    print("[rot] last [mapdata] lines (%d total):" % len(lines))
    for ln in lines[-8:]:
        print("   ", ln)
    return 0


if __name__ == "__main__":
    sys.exit(main())
