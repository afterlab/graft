#!/usr/bin/env bash
# Prints the CHANGELOG.md section of one version (the release notes), without its heading. Links into the repository become
# full addresses at the version's tag: a release page does not resolve relative ones.
# usage: packaging/notes.sh <version>
set -euo pipefail

version=$1
root=$(cd "$(dirname "$0")/.." && pwd)
section=$(awk -v v="$version" '
  index($0, "## [" v "]") == 1 { found = 1; next }
  found && /^## \[/ { exit }
  found && /^\[[^]]+\]: / { exit }
  found { print }
' "$root/CHANGELOG.md")
if [ -z "$(printf '%s' "$section" | tr -d '[:space:]')" ]; then
  echo "CHANGELOG.md has no section for $version" >&2
  exit 1
fi
printf '%s\n' "$section" | sed -E "s@\]\(((docs|examples|python|crates|packaging)/|README\.md)@](https://github.com/afterlab/graft/blob/v$version/\1@g"
