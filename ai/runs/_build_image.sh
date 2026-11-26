#!/usr/bin/bash
# Rebuild the ra2yrcpp builder image; retries transient failures.
# Log lives in $HOME (persists across WSL distro restarts, unlike /tmp).
cd ~/ra2yrcpp || exit 1
LOG=~/build_image.log
echo "=== BUILD RUN $(date) ===" >> "$LOG"
for i in 1 2 3 4 5; do
  echo "attempt $i $(date)" >> "$LOG"
  BUILDKIT_PROGRESS=plain docker build -t shmocz/ra2yrcpp:latest \
      -f docker/Dockerfile . >> "$LOG" 2>&1 && { echo "OK $(date)" >> "$LOG"; break; }
  sleep 30
done
echo "=== LOOP EXIT $(date) ===" >> "$LOG"
