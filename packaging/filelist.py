#!/usr/bin/env python3
"""The list of the files Graft ships, which an update needs to tell them from the user's.

usage: packaging/filelist.py <staged folder>        writes <staged folder>/graft.files
       packaging/filelist.py --tags <tag>... > crates/graft-core/src/program_folder/alphas.files
       (the files of versions from before there was such a list, read from git)

The first line is "graft files <count>", then one line per file: the first 16 digits of the SHA-256 of its content
without carriage returns (several when versions differ), and its path with slashes. crates/graft-core/src/program_folder
reads it. The program and the list itself are known by their names: signing changes the program after this runs.
"""

import hashlib
import pathlib
import subprocess
import sys

NAME = "graft.files"
BY_NAME = {"graft", "graft.exe", NAME}


def digest(data: bytes) -> str:
    return hashlib.sha256(data.replace(b"\r", b"")).hexdigest()[:16]


def text(files: dict[str, list[str]]) -> str:
    lines = [f"graft files {len(files)}"]
    lines += [f"{' '.join(hashes)} {path}" for path, hashes in sorted(files.items())]
    return "\n".join(lines) + "\n"


def staged(folder: pathlib.Path) -> None:
    files = {}
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if path.is_file() and name not in BY_NAME:
            files[name] = [digest(path.read_bytes())]
    if not files:
        sys.exit(f"{folder} has no files to list")
    (folder / NAME).write_text(text(files), encoding="utf-8", newline="\n")
    print(f"{len(files)} files in {folder / NAME}")


def tags(names: list[str]) -> None:
    root = pathlib.Path(__file__).resolve().parent.parent

    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=root, check=True, stdout=subprocess.PIPE).stdout

    blobs: dict[str, str] = {}
    files: dict[str, list[str]] = {}
    for tag in names:
        # What packaging/stage.sh copies.
        tree = git("ls-tree", "-r", "-z", tag, "python", "examples", "LICENSE", "assets/fonts/").decode()
        for entry in filter(None, tree.split("\0")):
            meta, path = entry.split("\t", 1)
            if path.startswith("assets/fonts/") and not path.startswith("assets/fonts/LICENSE-"):
                continue
            blob = meta.split()[2]
            if blob not in blobs:
                blobs[blob] = digest(git("cat-file", "blob", blob))
            known = files.setdefault(path, [])
            if blobs[blob] not in known:
                known.append(blobs[blob])
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdout.write(text(files))


if len(sys.argv) > 2 and sys.argv[1] == "--tags":
    tags(sys.argv[2:])
elif len(sys.argv) == 2:
    staged(pathlib.Path(sys.argv[1]))
else:
    sys.exit(__doc__)
