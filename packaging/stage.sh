#!/usr/bin/env bash
# Stages the files of an installed Graft into one folder for vpk pack: the program and what it looks for
# beside itself (the Python SDK, the worker and the built-in node packs under python/, the example
# workflows), plus the licences. Only files tracked by git are copied, so local environments, caches and
# outputs stay out. docs/building.md#packages describes the layout.
#
# usage: packaging/stage.sh <graft or graft.exe> <output folder>
set -euo pipefail

exe=$1
out=$2
root=$(cd "$(dirname "$0")/.." && pwd)

rm -rf "$out"
mkdir -p "$out"
cp "$exe" "$out/"
cd "$root"
git ls-files -z python examples LICENSE 'assets/fonts/LICENSE-*' | xargs -0 cp --parents -t "$out"
# The list by which an update tells Graft's files from the user's (crates/graft-core/src/program_folder).
python=python3
"$python" -c "" 2>/dev/null || python=python
"$python" packaging/filelist.py "$out"
echo "staged $(find "$out" -type f | wc -l) files in $out"
