#!/usr/bin/env bash
# First-run smoke test of an installed Graft, headless: a fresh data folder, then what a new user's first
# start does. `graft env plan`, `graft env sync` (uv, the managed Python and the CPU build of PyTorch, all
# fetched by Graft's own downloader and uv), then a graph with a Python node (the Vignette of
# examples/plugins/hello-image) that must write a PNG. CI runs it on Windows and Linux against the staged
# program (packaging/stage.sh); any failing step fails it.
#
# usage: packaging/first-run-smoke.sh <staged folder> <scratch folder>
# (CLI output goes to stderr as well as stdout, so each step's output is kept with 2>&1.)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
staged=$(cd "$1" && pwd)
mkdir -p "$2"
scratch=$(cd "$2" && pwd)

# Paths handed to graft.exe in the Windows form (C:/…); Git Bash only converts some of them on its own.
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi; }

exe="$staged/graft"
[ -f "$exe.exe" ] && exe="$exe.exe"
chmod +x "$exe" 2>/dev/null || true

# A machine that has never run Graft: an empty data folder, no uv or Python of the runner's, and no
# override of the PyTorch build (the driver check decides; CI runners have no NVIDIA GPU).
rm -rf "$scratch/data" "$scratch/outputs" "$scratch/out"
export GRAFT_DATA_DIR GRAFT_OUTPUT_DIR
GRAFT_DATA_DIR=$(native "$scratch/data")
GRAFT_OUTPUT_DIR=$(native "$scratch/outputs")
unset GRAFT_UV GRAFT_PYTHON_ROOT GRAFT_TORCH_INDEX GRAFT_UV_CACHE_DIR GRAFT_PLUGIN_DIRS GRAFT_MODEL_DIRS VIRTUAL_ENV CONDA_PREFIX
# No uv on Graft's PATH either: the setup must download its pinned uv, the step that failed on Windows.
# Only Graft runs with this PATH (it starts uv and Python by full path), so the script keeps its tools.
clean_path=""
IFS=: read -ra dirs <<< "$PATH"
for d in "${dirs[@]}"; do
  if [ -n "$d" ] && [ ! -e "$d/uv" ] && [ ! -e "$d/uv.exe" ]; then clean_path="${clean_path:+$clean_path:}$d"; fi
done
graft() { PATH=$clean_path "$exe" "$@"; }
# SMOKE_TORCH_INDEX=cpu keeps a machine with an NVIDIA GPU on the CPU build (a local run of this script).
if [ -n "${SMOKE_TORCH_INDEX:-}" ]; then export GRAFT_TORCH_INDEX=$SMOKE_TORCH_INDEX; fi

step() { printf '\n== %s\n' "$*"; }

step "graft --version"
graft --version

step "graft plugin add --link examples/plugins/hello-image"
graft plugin add --link --yes "$(native "$staged/examples/plugins/hello-image")"

step "graft env plan"
graft env plan 2>&1 | tee "$scratch/plan.txt"
grep -q "uv .*(package manager).*Downloaded once" "$scratch/plan.txt"
# No NVIDIA driver on the runner: the plan must say why the CPU build was chosen (the setup's Details).
grep -q "PyTorch CPU build: " "$scratch/plan.txt"

step "graft env sync"
graft env sync 2>&1 | tee "$scratch/sync.txt"

step "graft env status"
graft env status | tee "$scratch/status.txt"
grep -q "Ready" "$scratch/status.txt"
if grep -qv "Ready" "$scratch/status.txt"; then
  echo "an environment is not ready after the sync"
  exit 1
fi

step "graft run vignette.graft"
image=$(native "$root/assets/icon.png")
graft run "$(native "$staged/examples/plugins/hello-image/vignette.graft")" --headless \
  --set "n_load:file={\"path\": \"$image\"}" --out "$(native "$scratch/out")" 2>&1 | tee "$scratch/run.txt"

step "output"
found=$(find "$scratch/out" -name 'vignette*.png' -size +0 | head -1)
if [ -z "$found" ]; then
  echo "the run wrote no vignette PNG into $scratch/out"
  find "$scratch/out" -type f 2>/dev/null || true
  exit 1
fi
head -c 8 "$found" | od -An -tx1 | grep -q "89 50 4e 47"
echo "first run OK: $found"
