"""Whether a push needs the long tests: prints `code=true` or `code=false` for a CI job's outputs.

    python tools/ci_changes.py            what the run of GitHub Actions it is started in needs
    python tools/ci_changes.py <commit>   whether the files between that commit and HEAD are documentation and pictures only

On a branch the changes since the nearest commit that the same workflow passed are looked at, not only those of the last push: a
correction of a guide on top of code whose tests failed or were stopped runs them. Tags, main, t/* and a run started by hand always need
everything, and so does whatever this file cannot find out.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request
from pathlib import PurePosixPath

PICTURES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg", ".mp4"}


def is_documentation(path: str) -> bool:
    """A page or picture that no program and no test reads. Not among them: the contracts and their examples (tests read them), docs/nodes.md
    (generated, compared with the nodes) and CHANGELOG.md (built into the app)."""
    p = PurePosixPath(path)
    if p.parts[0] != "docs":
        return path in ("README.md", "CONTRIBUTING.md", "SECURITY.md", "CODE_OF_CONDUCT.md")
    return p.suffix in {".md", *PICTURES} and p.parts[1] != "contracts" and path != "docs/nodes.md"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def needs_tests(base: str) -> bool:
    changed = [name for name in git("diff", "--name-only", "--no-renames", "-z", base, "HEAD").split("\0") if name]
    other = [name for name in changed if not is_documentation(name)]
    print(f"{len(changed)} files changed since {base[:8]}, {len(other)} of them not documentation", *other[:10], sep="\n  ", file=sys.stderr)
    return bool(other)


def last_passed() -> str | None:
    """The nearest commit before HEAD, or HEAD, that this workflow passed on a push."""
    workflow = os.environ["GITHUB_WORKFLOW_REF"].partition("@")[0].rpartition("/")[2]
    url = f"{os.environ['GITHUB_API_URL']}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/{workflow}/runs?status=success&event=push&per_page=100"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        passed = {run["head_sha"] for run in json.load(answer)["workflow_runs"]}
    return next((commit for commit in git("rev-list", "--max-count=500", "HEAD").split() if commit in passed), None)


def decide() -> bool:
    event, ref = os.environ.get("GITHUB_EVENT_NAME"), os.environ.get("GITHUB_REF", "")
    if event == "pull_request":
        return needs_tests(git("merge-base", f"origin/{os.environ['GITHUB_BASE_REF']}", "HEAD").strip())
    if event != "push" or not ref.startswith("refs/heads/") or ref == "refs/heads/main" or ref.startswith("refs/heads/t/"):
        return True
    base = last_passed()
    return base is None or needs_tests(base)


def main(args: list[str]) -> int:
    try:
        code = needs_tests(args[0]) if args else decide()
    except Exception as err:  # noqa: BLE001 - whatever goes wrong here must not skip a test
        print(f"everything is tested: {err!r}", file=sys.stderr)
        code = True
    print(f"code={str(code).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
