#!/bin/bash
# Install the placement-mode build (RA2YRCPP_PLACE_MODE + PLACE_WATCH) into the
# probe instances, keeping the previous canonical build on disk.
set -e
NEW=/home/tyts/ra2yrcpp/cbuild/mingw-w64-i686-Release/pkg/bin/libra2yrcpp.dll
INS=/mnt/c/Projects/hsjj/ai/instances
BAK=$INS/libra2yrcpp.dll.bak_c6431a9
[ -f "$BAK" ] || cp "$INS/env1/libra2yrcpp.dll" "$BAK"
for n in env1 env2 env3 env4; do
  cp "$NEW" "$INS/$n/libra2yrcpp.dll"
done
md5sum "$BAK" "$INS"/env{1,2,3,4}/libra2yrcpp.dll | tr -d '\000\015'
