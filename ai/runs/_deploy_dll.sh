#!/usr/bin/env bash
set -euo pipefail
SRC=/home/tyts/ra2yrcpp/cbuild/mingw-w64-i686-Release/build/bin/libra2yrcpp.dll
DST=/mnt/c/Projects/hsjj/ai/instances
n=0
for d in "$DST"/env*/; do
  name=$(basename "$d")
  if [ "$name" = "env127" ]; then
    continue
  fi
  cp "$SRC" "$d/libra2yrcpp.dll"
  n=$((n + 1))
done
echo "deployed=$n"
md5sum "$SRC" "$DST/env1/libra2yrcpp.dll" "$DST/env7/libra2yrcpp.dll"
