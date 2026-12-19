"""The ffmpeg program the packs run."""

from __future__ import annotations

import functools
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import graft as g

log = logging.getLogger("graft.media")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def hint(tool: str) -> str:
    """How to tell Graft where `ffmpeg` or `ffprobe` is."""
    return (f"set the [media] {tool} key in the Graft config (or the GRAFT_{tool.upper()} environment variable) to the {tool} executable, "
            f"or put {tool} on PATH")


def configured(tool: str) -> Path | None:
    """The executable the `[media]` config keys name (the host passes them on as `GRAFT_FFMPEG` and `GRAFT_FFPROBE`), a file or its
    folder; None when the key is empty."""
    value = (os.environ.get(f"GRAFT_{tool.upper()}") or "").strip().strip('"')  # a quoted Windows path is common in config files
    if not value:
        return None
    p = Path(value)
    if p.is_dir():
        p = p / (tool + (".exe" if sys.platform == "win32" else ""))
    elif sys.platform == "win32" and not p.suffix and not p.is_file():
        p = p.with_name(p.name + ".exe")  # `C:\tools\ffmpeg` for `ffmpeg.exe`
    if not p.is_file():
        raise g.UserError(f"GRAFT_{tool.upper()} points to {value!r}, which is not a file; {hint(tool)}")
    return p


def _from_imageio() -> Path | None:
    try:
        import imageio_ffmpeg  # an optional package, with a build of its own for most platforms

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        return exe if exe.is_file() else None
    except Exception:  # noqa: BLE001 - absent, or no bundled binary for this platform
        return None


def version(exe: str) -> str:
    """The first line of what `exe -version` prints."""
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL).stdout
        return out.splitlines()[0] if out else "version unknown"
    except (OSError, subprocess.SubprocessError):
        return "version unknown"


@functools.lru_cache(maxsize=None)
def find_ffmpeg() -> str:
    """The ffmpeg executable: the one the `[media] ffmpeg` config key names (`GRAFT_FFMPEG`), else the one on `PATH`, else the one of
    the `imageio-ffmpeg` package. A `graft.UserError` that says what to do when there is none. Looked for and logged once."""
    found, where = configured("ffmpeg"), "environment"
    if found is None and (w := shutil.which("ffmpeg")):
        found, where = Path(w), "PATH"
    if found is None and (found := _from_imageio()):
        where = "imageio-ffmpeg"
    if found is None:
        raise g.UserError(f"ffmpeg was not found: {hint('ffmpeg')}")
    log.info("ffmpeg: %s (%s), %s", found, where, version(str(found)))
    return str(found)
