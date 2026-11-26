#!/bin/bash
# Install the placement-mode build into instances named on the command line
# (default: the stage-C training instance).  Keep the instances stopped --
# cp fails on a dll the game has loaded.
set -e
NEW=/home/tyts/ra2yrcpp/cbuild/mingw-w64-i686-Release/pkg/bin/libra2yrcpp.dll
INS=/mnt/c/Projects/hsjj/ai/instances
[ $# -gt 0 ] && NAMES="$*" || NAMES="env127"
for n in $NAMES; do
  cp "$NEW" "$INS/$n/libra2yrcpp.dll"
done
md5sum "$NEW" | tr -d '\000\015'
for n in $NAMES; do md5sum "$INS/$n/libra2yrcpp.dll" | tr -d '\000\015'; done
