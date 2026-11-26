#!/usr/bin/bash
# Build libra2yrcpp.dll from the mounted repo inside the builder image.
cd ~/ra2yrcpp || exit 1
LOG=~/build_dll.log
mkdir -p wine-dir
echo "=== DLL BUILD $(date) ===" >> "$LOG"
docker run --rm -e NPROC=2 \
  -v "$HOME/ra2yrcpp":/home/user/project \
  -v "$HOME/ra2yrcpp/wine-dir":/home/user/.wine \
  -u "$(id -u):$(id -u)" -w /home/user/project \
  shmocz/ra2yrcpp:latest ./scripts/tools.sh build-cpp >> "$LOG" 2>&1
rc=$?
echo "=== EXIT $rc $(date) ===" >> "$LOG"
if [ "$rc" = "0" ]; then
  ls -la cbuild/mingw-w64-i686-Release/pkg/bin/libra2yrcpp.dll >> "$LOG" 2>&1
fi
exit $rc
