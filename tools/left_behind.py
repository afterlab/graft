"""Whether the tests left anything in the folders of whoever ran them: no test may write into somebody's documents, settings, data or trash.

    python tools/left_behind.py before found.json
    ... the tests ...
    python tools/left_behind.py after found.json

Looks at the documents and the other folders a person keeps things in, at every folder of Graft beside its settings and data, and at the
trash, file by file; of the home folder itself and the settings folders only at the names, as other programs of the machine write there too.
Fails with every file that is new, changed or gone. The guard in the code is crates/graft-types/src/test_run.rs.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

WINDOWS = os.name == "nt"
OWN = ("Desktop", "Documents", "Downloads", "Music", "Pictures", "Videos")
GRAFT = ("graft", "graft-app")


def documents() -> Iterator[Path]:
    """Where the system says the documents are, which need not be in the home folder."""
    ask = (["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('MyDocuments')"] if WINDOWS else ["xdg-user-dir", "DOCUMENTS"])
    try:
        said = subprocess.run(ask, capture_output=True, encoding="utf-8", timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return
    if said and Path(said) != Path.home():
        yield Path(said)


def places() -> tuple[list[Path], list[Path]]:
    """The folders looked at with all that is in them, and those of which only the names count."""
    home = Path.home()
    if WINDOWS:
        settings = [Path(os.environ[name]) for name in ("APPDATA", "LOCALAPPDATA") if os.environ.get(name)]
        drives = {Path(p).anchor for p in (str(home), os.getcwd(), os.environ.get("TEMP", "")) if p}
        trash = [Path(drive) / "$Recycle.Bin" for drive in sorted(drives) if drive]
        names = [home]
    else:
        data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
        config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
        settings = [data, config, Path(os.environ.get("XDG_CACHE_HOME") or home / ".cache")]
        trash = [data / "Trash", *(Path(top) / f".Trash-{os.getuid()}" for top in ("/", "/tmp", os.getcwd()))]
        names = [home, data, config]
    whole = [*(home / name for name in OWN), *documents(), *(folder / name for folder in settings for name in GRAFT), *trash]
    return whole, names


def in_the_bin(path: str) -> bool:
    """Whether a path in a recycle bin of Windows is something thrown away: $R... is the file or folder itself. Windows makes the folders
    of the bin and their desktop.ini when it is looked at, and can leave the note $I... of a file that was taken out again, as the one test
    of the real bin does (viewer/trash.rs in graft-ui)."""
    parts = path.replace("\\", "/").split("/")
    return "$Recycle.Bin" not in parts or any(part.startswith("$R") and part != "$Recycle.Bin" for part in parts)


def look() -> dict[str, list[int]]:
    """Every file with its size and when it was written; a folder has neither."""
    whole, names = places()
    found: dict[str, list[int]] = {}
    for top in whole:
        for folder, folders, files in os.walk(top):
            found[folder] = []
            for name in files:
                path = os.path.join(folder, name)
                try:
                    stat = os.lstat(path)
                except OSError:
                    continue
                found[path] = [stat.st_size, stat.st_mtime_ns]
    found = {path: what for path, what in found.items() if in_the_bin(path)}
    for folder in names:
        try:
            found |= {str(path): [] for path in folder.iterdir() if str(path) not in found}
        except OSError:
            continue
    return found


def compare(before: dict[str, list[int]], after: dict[str, list[int]]) -> list[str]:
    lines = [f"new: {path}" for path in sorted(after.keys() - before.keys())]
    lines += [f"gone: {path}" for path in sorted(before.keys() - after.keys())]
    return lines + [f"changed: {path}" for path in sorted(before.keys() & after.keys()) if before[path] and after[path] and before[path] != after[path]]


def main(args: list[str]) -> int:
    if len(args) != 2 or args[0] not in ("before", "after"):
        print(__doc__, file=sys.stderr)
        return 2
    kept, now = Path(args[1]), look()
    if args[0] == "before":
        kept.write_text(json.dumps(now), encoding="utf-8")
        print(f"{len(now)} files and folders are there")
        return 0
    left = compare(json.loads(kept.read_text(encoding="utf-8")), now)
    for line in left:
        print(line)
    if left:
        print("::error::the tests wrote into the folders of whoever runs them (tools/left_behind.py)")
        return 1
    print("the tests left nothing behind")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    raise SystemExit(main(sys.argv[1:]))
