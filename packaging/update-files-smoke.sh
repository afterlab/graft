#!/usr/bin/env bash
# Windows: nothing a user keeps in Graft's program folder (`current`, which every update replaces) is ever lost.
# With the published portable zip of an earlier version and the real Update.exe and Setup.exe:
#   1. a user's files all over `current`, the update to this build, a second update from this build to itself, and one
#      while another program has a file open;
#   2. the same for portable mode (graft.portable with data, workflows and config.toml in `current`);
#   3. Setup.exe of this build over that version, again over itself, then the uninstaller, then Setup.exe again.
# After each step every file is there with its content, and nothing of Graft's own is among them.
#
# It writes to the real per-user folders (the file type, an uninstall entry), so it runs on a throwaway machine (CI).
#
# usage: packaging/update-files-smoke.sh <portable zip of the old version> <new full .nupkg> <new Setup.exe> <new version> <scratch folder>
set -euo pipefail

zip=$1 package=$2 setup=$3 version=$4
mkdir -p "$5"
scratch=$(cd "$5" && pwd)
native() { cygpath -m "$1"; }
step() { printf '\n== %s\n' "$*"; }
fail() { echo "FAILED: $*"; exit 1; }
unset GRAFT_UV GRAFT_PYTHON_ROOT GRAFT_PLUGIN_DIRS GRAFT_MODEL_DIRS GRAFT_DATA_DIR GRAFT_OUTPUT_DIR
updater_log="$(cygpath "$LOCALAPPDATA")/velopack/velopack_graft-app.log"
# Everything in one place: the profile's data folder belongs to other tests.
GRAFT_DATA_DIR=$(native "$scratch/data")
export GRAFT_DATA_DIR

unpack() {
  rm -rf "$1" && mkdir -p "$1"
  /c/Windows/System32/tar.exe -xf "$(native "$zip")" -C "$(native "$1")"
}
# What Restart to Update starts (velopack's wait_exit_then_apply_updates), without the restart.
apply() {
  mkdir -p "$1/packages"
  cp "$package" "$1/packages/"
  "$1/Update.exe" apply --silent --norestart --package "$(native "$1/packages/$(basename "$package")")" \
    --root "$(native "$1")" --packageDir "$(native "$1/packages")"
}
update() {
  apply "$1"
  "$1/current/graft.exe" --version | tr -d '\r' | grep -x "graft $version" || fail "the program is not $version"
}

# put <root>: a user's files in the program folder. One edits an example, one lies beside the examples and uses their
# picture, and `data` is only a folder of that name without portable mode.
put() {
  local c="$1/current" n=$2
  mkdir -p "$c/workflows/deep" "$c/models/checkpoints" "$c/pictures" "$c/python/plugins/mine" "$c/data"
  echo "notes $n" > "$c/notes $n.txt"
  echo "{\"n\": $n}" > "$c/workflows/a $n.graft"
  echo "{\"n\": $n}" > "$c/workflows/deep/b $n.graft"
  echo "weights $n" > "$c/models/checkpoints/m$n.safetensors"
  echo "picture $n" > "$c/pictures/p$n.png"
  echo "{\"n\": $n}" > "$c/python/plugins/mine/$n.json"
  echo "seeds $n" > "$c/data/seeds$n"
  echo "{\"n\": $n, \"image\": \"input/fox.jpg\"}" > "$c/examples/mine $n.graft"
  echo "{\"edited\": $n}" > "$c/examples/sdxl-basic.graft"
}
# list <n>...: those files as they lie in "My files".
list() {
  echo "examples/input/fox.jpg"
  echo "examples/sdxl-basic.graft"
  for n in "$@"; do
    [ "$n" = 1 ] || echo "examples/sdxl-basic ($n).graft"
    printf '%s\n' "notes $n.txt" "workflows/a $n.graft" "workflows/deep/b $n.graft" "models/checkpoints/m$n.safetensors" \
      "pictures/p$n.png" "python/plugins/mine/$n.json" "data/seeds$n" "examples/mine $n.graft"
  done
}
# kept <root> <n>...: exactly those files are in "My files", with their content, and none is left in `current`.
kept() {
  local dir="$1/My files" c="$1/current"
  shift
  [ -d "$dir" ] || fail "there is no $dir"
  diff <(list "$@" | sort) <(cd "$dir" && find . -type f | sed 's#^\./##' | sort) || fail "not exactly the user's files are in $dir"
  for n in "$@"; do
    grep -qx "notes $n" "$dir/notes $n.txt"
    grep -q "\"n\": $n" "$dir/workflows/a $n.graft"
    grep -q "\"n\": $n" "$dir/workflows/deep/b $n.graft"
    grep -qx "weights $n" "$dir/models/checkpoints/m$n.safetensors"
    grep -qx "picture $n" "$dir/pictures/p$n.png"
    grep -q "\"n\": $n" "$dir/python/plugins/mine/$n.json"
    grep -qx "seeds $n" "$dir/data/seeds$n"
    grep -q "\"n\": $n" "$dir/examples/mine $n.graft"
  done
  cmp "$dir/examples/input/fox.jpg" "$c/examples/input/fox.jpg"
  grep -q '"edited": 1' "$dir/examples/sdxl-basic.graft"
  if grep -q edited "$c/examples/sdxl-basic.graft" || [ -e "$c/workflows" ]; then fail "the program is not as it was shipped"; fi
  if ls -d "$(dirname "$c")/packages/previous version"* 2>/dev/null; then fail "the old version is still there"; fi
  echo "all there: $(find "$dir" -type f | wc -l) files"
}

app="$scratch/Graft"
step "1. files in the program folder"
unpack "$app"
"$app/current/graft.exe" --version
# What Python writes there by itself is not the user's.
mkdir -p "$app/current/python/graft-sdk/src/graft/__pycache__"
echo cache > "$app/current/python/graft-sdk/src/graft/__pycache__/x.cpython-312.pyc"
put "$app" 1
mkdir -p "$scratch/data/ui"
tab() { "$python" -c 'import json, sys; print(json.dumps({"version": 1, "tabs": [{"path": sys.argv[1]}]}))' "$1"; }
python=$(command -v python)
root=$(cygpath -w "$app")
tab "$root\\current\\workflows\\a 1.graft" > "$scratch/data/ui/tabs.json"
update "$app"
kept "$app" 1
diff --strip-trailing-cr <(tab "$root\\My files\\workflows\\a 1.graft") "$scratch/data/ui/tabs.json" || fail "the open tab does not follow its file"

step "1b. again, from this build to itself"
put "$app" 2
update "$app"
kept "$app" 1 2

step "1c. a file another program has open: no update, nothing moved, and the file is named"
held="$app/current/models/held.safetensors"
mkdir -p "$(dirname "$held")"
echo held > "$held"
echo also > "$app/current/also.txt"
"$python" -c 'import sys, time; f = open(sys.argv[1]); print("open", flush=True); time.sleep(300)' "$(native "$held")" > "$scratch/held.txt" &
holder=$!
for _ in $(seq 50); do if grep -q open "$scratch/held.txt"; then break; fi; sleep 0.2; done
if apply "$app"; then fail "an update went through a file in use"; fi
grep -qx held "$held"
grep -qx also "$app/current/also.txt"
grep '"refused"' "$app/packages/moved-files.json" | grep held.safetensors || fail "the file in the way is not named"
"$app/current/graft.exe" --version
kill "$holder"
wait "$holder" || true
update "$app"
grep -qx held "$app/My files/models/held.safetensors"
grep -qx also "$app/My files/also.txt"

step "2. portable mode"
app="$scratch/Portable"
unpack "$app"
unset GRAFT_DATA_DIR
c="$app/current"
echo on > "$c/graft.portable"
mkdir -p "$c/data/ui" "$c/workflows"
echo seven > "$c/data/seeds"
echo mine > "$c/workflows/a.graft"
echo notes > "$c/notes.txt"
printf '# mine\noutputs_dir = "%s/data/pictures"\n' "$(native "$c")" > "$c/config.toml"
portable_there() {
  [ "$(cat "$app/data/seeds")" = seven ] && [ "$(cat "$app/workflows/a.graft")" = mine ] && [ -f "$app/graft.portable" ] || fail "portable data is gone"
  grep -qx "# mine" "$app/config.toml"
  grep -q "outputs_dir = \"$(native "$app")/data/pictures\"" "$app/config.toml" || { cat "$app/config.toml"; fail "the outputs folder does not follow"; }
  [ "$(cat "$app/My files/notes.txt")" = notes ]
  if [ -e "$c/data" ] || [ -e "$c/config.toml" ]; then fail "portable data is still in the folder an update replaces"; fi
}
update "$app"
portable_there
update "$app"
portable_there
export GRAFT_DATA_DIR

step "3. Setup.exe over an installed Graft"
GRAFT_DATA_DIR=$(native "$scratch/data")
app="$scratch/Installed"
run_setup() {
  "$setup" --silent --installto "$(cygpath -w "$app")" --log "$(cygpath -w "$scratch/setup.log")"
  "$app/current/graft.exe" --version | tr -d '\r' | grep -x "graft $version" || fail "the program is not $version"
}
unpack "$app"
rm "$app/.portable"
put "$app" 1
run_setup
kept "$app" 1
step "3b. Setup.exe again, over this build"
put "$app" 2
run_setup
kept "$app" 1 2
step "3c. the uninstaller"
"$app/Update.exe" uninstall --silent
for _ in $(seq 30); do [ -e "$app" ] || break; sleep 1; done
[ ! -e "$app" ] || fail "the uninstaller left $app"
diff <(list 1 2 | sort) <(cd "$app - My files/My files" && find . -type f | sed 's#^\./##' | sort) || fail "the uninstaller took files of the user"
step "3d. installed again"
run_setup
kept "$app" 1 2
[ ! -e "$app - My files" ] || fail "the files are there twice"
"$app/Update.exe" uninstall --silent

if [ -f "$updater_log" ]; then cp "$updater_log" "$scratch/updater.log"; fi
grep -E "hook|Removed temp|Backing up|timed out" "$scratch/updater.log" | tail -40 || true
echo "files OK"
