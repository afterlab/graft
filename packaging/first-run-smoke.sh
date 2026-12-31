#!/usr/bin/env bash
# First-run smoke test of an installed Graft, headless: a fresh data folder, then what a new user's first
# start does. `graft env plan`, `graft env sync` (uv through Graft's own downloader, the step that failed on
# Windows in 0.1.0-alpha.1; the managed Python, the CPU build of PyTorch and the plugins' packages through
# uv's downloader), then a graph with a Python node (the Vignette of examples/plugins/hello-image) that must
# write a PNG, then removing the linked plugin again. It also fails when a committed plugin manifest is out
# of date in the package (line endings changed by the checkout, say). CI runs it on Windows and Linux
# against the staged program (packaging/stage.sh); any failing step fails it.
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
# A package whose committed manifests do not match its code warns on every start and rebuilds them.
no_stale_manifests() {
  if grep -E "manifest is out of date|does not match its code" "$1"; then
    echo "a committed plugin manifest is out of date in the package (see above)"
    exit 1
  fi
}

step "graft --version"
graft --version

step "graft plugin add --link examples/plugins/hello-image"
graft plugin add --link --yes "$(native "$staged/examples/plugins/hello-image")" 2>&1 | tee "$scratch/add.txt"
no_stale_manifests "$scratch/add.txt"

step "graft env plan"
graft env plan 2>&1 | tee "$scratch/plan.txt"
grep -q "uv .*(package manager).*Downloaded once" "$scratch/plan.txt"
no_stale_manifests "$scratch/plan.txt"
# No NVIDIA driver on the runner: the plan must say why the CPU build was chosen (the setup's Details), and
# the reason must be that none was found (not a time-out, not a leaked GRAFT_TORCH_INDEX).
if [ -n "${SMOKE_TORCH_INDEX:-}" ]; then
  grep -q "CPU build of PyTorch, which is many times slower than a graphics card. The variable GRAFT_TORCH_INDEX chooses" "$scratch/plan.txt"
else
  grep -q "CPU build of PyTorch, which is many times slower than a graphics card. No NVIDIA driver was found." "$scratch/plan.txt"
  grep -q "nvidia-smi was not found" "$scratch/plan.txt"
fi
# The CPU build comes from the CPU wheel index alone: none of the CUDA wheels a CUDA lock lists (on Linux
# torch's nvidia-* and triton dependencies, about 2.7 GB). The plan's PyTorch step stays under 400 MB.
torch_line=$(grep -E "^  PyTorch .*CPU only build" "$scratch/plan.txt" | head -1 || true)
torch_mb=$(printf '%s\n' "$torch_line" | sed -nE 's/.* ([0-9.]+) (kB|MB|GB)  .*/\1 \2/p' \
  | awk '{ m = $1; if ($2 == "GB") m *= 1000; if ($2 == "kB") m /= 1000; printf "%d", m }')
if [ -z "$torch_mb" ] || [ "$torch_mb" -ge 400 ]; then
  echo "the plan's PyTorch CPU build is not under 400 MB: ${torch_line:-no PyTorch CPU build line}"
  exit 1
fi
echo "PyTorch CPU build in the plan: $torch_mb MB"

step "graft env sync"
graft env sync 2>&1 | tee "$scratch/sync.txt"
# bpy (Blender as a Python module, for graft.sand3d) comes only for a user who wants Sand3D: never in the first-run setup.
if grep -qi "bpy" "$scratch/plan.txt" "$scratch/sync.txt"; then
  echo "the first-run setup lists bpy"
  exit 1
fi

step "graft env status"
graft env status | tee "$scratch/status.txt"
grep -q "Ready" "$scratch/status.txt"
# ... and the sync installed no CUDA library wheels.
cuda_dirs=$(find "$scratch/data" -type d -path "*site-packages/nvidia" 2>/dev/null | head -3)
if [ -n "$cuda_dirs" ]; then
  echo "the CPU environment has CUDA library wheels installed: $cuda_dirs"
  exit 1
fi
# graft.sand3d's environment is built on demand: it stays Missing until a workflow uses it.
grep -q "Missing.*graft.sand3d" "$scratch/status.txt"
if grep -v "graft.sand3d" "$scratch/status.txt" | grep -qv "Ready"; then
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
echo "the run wrote $found"

# Removing a linked plugin removes the link only (it failed with "Access is denied" on Windows), never the
# developer's folder it points at.
step "graft plugin remove example.image"
graft plugin remove example.image 2>&1 | tee "$scratch/remove.txt"
grep -q "^removed" "$scratch/remove.txt"
link="$scratch/data/plugins/example.image"
if [ -e "$link" ] || [ -L "$link" ]; then
  echo "the link $link is still there after the remove"
  exit 1
fi
[ -f "$staged/examples/plugins/hello-image/vignette.graft" ]
[ -f "$staged/examples/plugins/hello-image/graft-plugin.json" ]
echo "first run OK: $found"
