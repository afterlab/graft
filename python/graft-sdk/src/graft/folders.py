"""The folders Graft searches for models, for code that finds a small file by its name (an embedding, a preview decoder)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

_dirs: tuple[Path, ...] = ()


def provide(dirs: Iterable[str | Path]) -> None:
    """The worker's: the folders of the app, sent with every task."""
    global _dirs
    _dirs = tuple(Path(d) for d in dirs)


def model_folders() -> tuple[Path, ...]:
    """Every model folder of the running app, in its order: those of Preferences, the download folder and Graft's own. Ask again in
    every run, they can change while Graft is open. Outside the app: the list in `GRAFT_MODEL_DIRS`."""
    return _dirs or tuple(Path(d) for d in os.environ.get("GRAFT_MODEL_DIRS", "").split(os.pathsep) if d)
