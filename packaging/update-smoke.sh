#!/usr/bin/env bash
# Update smoke test on Windows: a published Graft with a user's things, updated in place by its own updater.
# It unpacks the published portable zip of an earlier version, gives it settings, a variable, two plugins (one
# linked, one from git) and a workflow, builds the Python environment and runs the workflow. Then the Update.exe
# of that version installs the new package, as Restart to Update does, and the new version must have all of it:
# the files unchanged, the plugins without a problem, and the workflow runs into the folder the settings name.
# A file in the program's folder must be beside it afterwards; packaging/update-files-smoke.sh has many more of those.
# Last, the update from this build to itself.
#
# It uses the real per-user folders, so it runs on a throwaway machine only (CI) and refuses when they exist.
#
# usage: packaging/update-smoke.sh <portable zip of the old version> <new full .nupkg> <new version> <scratch folder>
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
zip=$1 package=$2 version=$3
mkdir -p "$4"
scratch=$(cd "$4" && pwd)
native() { cygpath -m "$1"; }
step() { printf '\n== %s\n' "$*"; }
fail() { echo "FAILED: $*"; exit 1; }

config="$(cygpath "$APPDATA")/graft/config"
data="$(cygpath "$LOCALAPPDATA")/graft/data"
[ -z "$(find "$config" "$data" -type f 2>/dev/null | head -1)" ] || fail "this user has Graft data already ($config, $data)"
unset GRAFT_UV GRAFT_PYTHON_ROOT GRAFT_TORCH_INDEX GRAFT_PLUGIN_DIRS GRAFT_MODEL_DIRS GRAFT_DATA_DIR GRAFT_OUTPUT_DIR

app="$scratch/Graft"
rm -rf "$app" && mkdir -p "$app"
# Windows' own tar reads zip files; Git Bash has no unzip.
/c/Windows/System32/tar.exe -xf "$(native "$zip")" -C "$(native "$app")"
graft() { "$app/current/graft.exe" "$@"; }
# What Restart to Update starts (velopack's wait_exit_then_apply_updates), without the restart.
update() {
  mkdir -p "$app/packages"
  cp "$package" "$app/packages/"
  "$app/Update.exe" apply --silent --norestart --package "$(native "$app/packages/$(basename "$package")")" \
    --root "$(native "$app")" --packageDir "$(native "$app/packages")"
}
step "the old version"
graft --version | tee "$scratch/old-version.txt"

step "a user's settings, variable, plugins and workflow"
out="$scratch/My pictures"
mkdir -p "$config" "$data" "$out" "$scratch/workflows"
printf 'outputs_dir = "%s"\n\n[preview]\nsize = 512\n\n[approvals]\nagent_actions = "allow"\n' "$(native "$out")" > "$config/config.toml"
printf '{"sound": false, "notification": false, "only_in_background": true, "keep_awake": false, "run_on_change": false}' > "$data/run-options.json"
graft vars set SITE https://example.org
cp -r "$app/current/examples/plugins/hello-image" "$scratch/hello-image"
graft plugin add --link --yes "$(native "$scratch/hello-image")"
graft plugin add --yes https://github.com/afterlab/graft-heic
flow="$scratch/workflows/my vignette.graft"
sed "s#../../input/fox.jpg#$(native "$repo/assets/icon.png")#" "$scratch/hello-image/vignette.graft" > "$flow"
graft env sync 2>&1 | tee "$scratch/old-sync.txt"
graft run "$(native "$flow")" --headless
[ "$(find "$out" -name 'vignette*.png' | wc -l)" = 1 ] || fail "the old version wrote no picture"

kept=("$config/config.toml" "$data/run-options.json" "$data/variables.toml" "$flow")
sha256sum "${kept[@]}" > "$scratch/kept.sha256"
graft plugin list --json > "$scratch/old-plugins.json"

step "the update, by the old version's own updater"
echo "beside the program" > "$app/current/probe.txt"
update
graft --version | tee "$scratch/new-version.txt"
tr -d '\r' < "$scratch/new-version.txt" | grep -x "graft $version" || fail "the program is not $version"
# The update replaced the program's folder. What the old version and Python wrote in there by themselves is not kept.
[ "$(cd "$app/My files" && find . -type f)" = ./probe.txt ] || { find "$app/My files"; fail "not exactly the user's file was kept"; }
grep -qx "beside the program" "$app/My files/probe.txt"

step "everything is there"
sha256sum -c "$scratch/kept.sha256"
graft vars list | grep -x "SITE=https://example.org"
graft plugin list --json > "$scratch/new-plugins.json"
python - "$scratch/old-plugins.json" "$scratch/new-plugins.json" <<'PY'
import json, sys
old, new = ({p["name"]: p for p in json.load(open(f, encoding="utf-8")) if not p["name"].startswith("graft.")} for f in sys.argv[1:])
print("plugins before:", sorted(old), "after:", sorted(new))
assert {"example.image", "graftext.heic"} <= set(old) and set(old) == set(new), "a plugin is gone"
for name, p in new.items():
    assert p.get("version") == old[name].get("version"), (name, p.get("version"))
    assert not p.get("errors") and not p.get("problems"), p
PY

step "the workflow runs in the new version"
graft validate "$(native "$flow")"
graft env sync 2>&1 | tee "$scratch/new-sync.txt"
graft run "$(native "$flow")" --headless --set n_vig:strength=0.4
[ "$(find "$out" -name 'vignette*.png' | wc -l)" = 2 ] || fail "the new version wrote no second picture into $out"
sha256sum -c "$scratch/kept.sha256"

step "a second update, from this build to itself"
echo "another" > "$app/current/probe.txt"
update
graft --version
grep -qx "beside the program" "$app/My files/probe.txt"
grep -qx "another" "$app/My files/probe (2).txt"
[ "$(find "$app/My files" -type f | wc -l)" = 2 ] || { find "$app/My files"; fail "not exactly the user's files were kept"; }
graft validate "$(native "$flow")"
sha256sum -c "$scratch/kept.sha256"
echo "update OK"
