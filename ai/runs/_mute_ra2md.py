"""Mute all RA2MD sound output.

RA2MD.INI is a single file hard-linked across game_ai1 and every
instances\env* directory, so editing it in place (without replacing the
file) silences all training instances and the manual game at once.

Backup of the original values is stored at ai\runs\RA2MD.INI.orig.
"""
import shutil
import subprocess
from pathlib import Path

P = Path(r"C:\Projects\hsjj\ai\instances\env127\RA2MD.INI")
BAK = Path(r"C:\Projects\hsjj\ai\runs\RA2MD.INI.orig")
G = Path(r"C:\Projects\hsjj\ai\game_ai1\RA2MD.INI")

if not BAK.exists():
    shutil.copy2(P, BAK)
    print("backup ->", BAK)

with open(P, "r", encoding="latin-1", newline="") as f:
    txt = f.read()

pairs = [
    ("SoundVolume=0.700000", "SoundVolume=0.000000"),
    ("VoiceVolume=0.700000", "VoiceVolume=0.000000"),
    ("ScoreVolume=0.400000", "ScoreVolume=0.000000"),
    ("ClientVolume=0.3", "ClientVolume=0.0"),
    ("InGameMusic=yes", "InGameMusic=no"),
    ("PlayMainMenuMusic=True", "PlayMainMenuMusic=False"),
    ("PlaySoundOnGameHosted=True", "PlaySoundOnGameHosted=False"),
]
applied = 0
for a, b in pairs:
    if a in txt:
        txt = txt.replace(a, b)
        applied += 1
    else:
        print("MISS:", a)

# In-place write (truncate the same file, keep the hard link).
with open(P, "r+", encoding="latin-1", newline="") as f:
    f.write(txt)
    f.truncate()
print("applied", applied, "/", len(pairs))

v = G.read_text(encoding="latin-1")
i = v.find("[Audio]")
print(v[i:i + 260])
hl = subprocess.run(["fsutil", "hardlink", "list", str(P)],
                    capture_output=True, text=True).stdout
print("hardlinks still:", hl.count("RA2MD.INI"))
