#!/usr/bin/bash
# Build libra2yrcpp.dll from the mounted repo inside the builder image.
# Baseline (unmodified) source first; parallel capped to keep the bench alive.
cd ~/ra2yrcpp || exit 1
LOG=~/build_dll.log
mkdir -p wine-dir
echo "=== DLL BUILD $(date) ===" >> "$LOG"
docker run --rm -e NPROC=2 \
  -v "$HOME/ra2yrcpp":/home/user/project \
  -v "$HOME/ra2yrcpp/wine-dir":/home/user/.wine \
  -u "$(id -u):$(id -u)" -w /home/user/project \
  shmocz/ra2yrcpp:latest ./scripts/tools.sh build-cpp >> "$LOG" 2>&1
echo "=== EXIT $? $(date) ===" >> "$LOG"
ls -la cbuild/*/build/libra2yrcpp.dll >> "$LOG" 2>&1
