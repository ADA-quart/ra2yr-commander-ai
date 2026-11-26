"""One-shot: cap parallelism + drop cppcheck in ~/ra2yrcpp/docker/Dockerfile.

The image build runs while the bench still occupies the machine, so the
compiles are capped to 2 jobs; cppcheck is a lint-only tool and is skipped
entirely (not needed to build libra2yrcpp.dll).
"""
import re
from pathlib import Path

p = Path.home() / "ra2yrcpp" / "docker" / "Dockerfile"
s = p.read_text()
n_par = s.count("$(nproc)")
s = s.replace("$(nproc)", "2")
pat = re.compile(r"\n# Build newer cppcheck\n.*?\n\n# Remove temporary packages",
                 re.S)
s, n_cc = pat.subn(
    "\n# Build newer cppcheck: SKIPPED (not needed for dll build)"
    "\n\n# Remove temporary packages", s)
p.write_text(s)
print("nproc->2 replacements:", n_par, "| cppcheck blocks removed:", n_cc)
