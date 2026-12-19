"""Finding and running ffmpeg and ffprobe.

Discovery order (contract control-media section 7): the environment (`GRAFT_FFMPEG` / `GRAFT_FFPROBE`, which the host
fills from the `[media]` config keys), `PATH` (`ffmpeg.exe` on Windows), then the binary of the optional
`imageio-ffmpeg` package. Processes start from argument vectors, never a shell string; user paths are made absolute
and passed as `file:` URLs after `-i`, so a name starting with `-` is never an option and `pipe:`, `http:` or
`concat:` names are never protocols. Inputs run with a protocol whitelist of `file,pipe`. stderr goes to a temp file
(never a pipe that can fill up) and its tail is reported on failure. A cancelled task kills its child through a
watchdog thread, so a blocked read or write returns at once.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import graft as g
from os import getenv

log = logging.getLogger("graft.media")

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BASE = ["-nostdin", "-hide_banner", "-loglevel", "error"]
INPUT_OPTS = ["-protocol_whitelist", "file,pipe"]
MAX_PROBE_BYTES = 4 << 20
MAX_SIDE = 16384
MAX_STDERR = 4000
_CONFIG_HINT = {
    "ffmpeg": "set the [media] ffmpeg key in the Graft config (or the GRAFT_FFMPEG environment variable) to the ffmpeg executable, or put ffmpeg on PATH",
    "ffprobe": "set the [media] ffprobe key in the Graft config (or the GRAFT_FFPROBE environment variable) to the ffprobe executable, or put ffprobe on PATH",
}


# ---- discovery ----


def _from_env(tool: str) -> Path | None:
    value = (getenv(f"GRAFT_{tool.upper()}") or "").strip().strip('"')  # a quoted Windows path is common in config files
    if not value:
        return None
    p = Path(value)
    if p.is_dir():
        p = p / (tool + (".exe" if sys.platform == "win32" else ""))
    elif sys.platform == "win32" and not p.suffix and not p.is_file():
        p = p.with_name(p.name + ".exe")  # `C:\tools\ffmpeg` for `ffmpeg.exe`
    if not p.is_file():
        raise g.UserError(f"GRAFT_{tool.upper()} points to {value!r}, which is not a file; {_CONFIG_HINT[tool]}")
    return p


def _from_imageio() -> Path | None:
    try:
        import imageio_ffmpeg  # optional dependency of this plugin

        exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        return exe if exe.is_file() else None
    except Exception:  # noqa: BLE001 - optional package: absent, or no bundled binary for this platform
        return None


@functools.lru_cache(maxsize=None)
def find(tool: str) -> str:
    """The executable of `ffmpeg` or `ffprobe`; logged once. A missing one is a user error naming the config key."""
    found = _from_env(tool)
    where = "environment"
    if found is None and (w := shutil.which(tool)):
        found, where = Path(w), "PATH"
    if found is None and tool == "ffmpeg" and (found := _from_imageio()):
        where = "imageio-ffmpeg"
    if found is None and tool == "ffprobe":
        sibling = find("ffmpeg") if _has("ffmpeg") else None
        if sibling:
            cand = Path(sibling).with_name("ffprobe" + (".exe" if sibling.lower().endswith(".exe") else ""))
            if cand.is_file():
                found, where = cand, "next to ffmpeg"
    if found is None:
        raise g.UserError(f"{tool} was not found: {_CONFIG_HINT[tool]}")
    exe = str(found)
    log.info("%s: %s (%s), %s", tool, exe, where, _version(exe))
    return exe


def _has(tool: str) -> bool:
    try:
        find(tool)
        return True
    except g.UserError:
        return False


def _version(exe: str) -> str:
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=20, creationflags=NO_WINDOW, stdin=subprocess.DEVNULL).stdout
        return out.splitlines()[0] if out else "version unknown"
    except (OSError, subprocess.SubprocessError):
        return "version unknown"


@functools.lru_cache(maxsize=None)
def encoders() -> frozenset[str]:
    """Names of the encoders this ffmpeg build offers."""
    out = Proc([find("ffmpeg"), *BASE, "-encoders"], capture=True).read_all(limit=1 << 20).decode("utf-8", "replace")
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6 and parts[0][0] in "VAS":
            names.add(parts[1])
    return frozenset(names)


# ---- paths ----


def long_path(path: Path) -> str:
    """Absolute path string; on Windows the `\\\\?\\` long-path form for paths beyond the classic limit."""
    p = Path(os.path.abspath(path))
    s = str(p)
    if sys.platform == "win32" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        s = "\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s
    return s


def url(path: Path) -> str:
    """`file:` URL (not percent-encoded) for an absolute path: never an option, never another protocol."""
    return "file:" + long_path(path)


def check_input(path: Path, what: str = "file") -> Path:
    path = Path(path)
    if not path.is_file():
        raise g.UserError(f"the {what} {path.name!r} does not exist or is not a regular file")
    return path


def seconds(value: float) -> str:
    return f"{max(float(value), 0.0):.6f}"


# ---- processes ----


class Proc:
    """One child process with optional stdin/stdout pipes, stderr in a temp file and a cancel watchdog."""

    def __init__(self, argv: list[str], *, stdin: bool = False, capture: bool = False, ctx: g.Context | None = None):
        self.argv = argv
        self._err: BinaryIO = tempfile.TemporaryFile()
        self.p = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=self._err,
            creationflags=NO_WINDOW,
        )
        self._done = threading.Event()
        if ctx is not None:
            threading.Thread(target=self._watch, args=(ctx,), daemon=True, name="ffmpeg-cancel").start()

    def _watch(self, ctx: g.Context) -> None:
        while not self._done.wait(0.1):
            if ctx.cancelled:
                self.kill()
                return

    # -- io --

    def write(self, data: bytes | memoryview) -> bool:
        """False when the process closed its input (it failed; read `error()`)."""
        try:
            self.p.stdin.write(data)  # type: ignore[union-attr]
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def close_stdin(self) -> None:
        try:
            if self.p.stdin:
                self.p.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def read(self, n: int) -> bytes:
        """Exactly `n` bytes, or fewer at the end of the stream."""
        out = self.p.stdout.read(n)  # type: ignore[union-attr]
        return out or b""

    def read_all(self, limit: int) -> bytes:
        data = self.p.stdout.read(limit + 1)  # type: ignore[union-attr]
        if len(data) > limit:
            self.kill()
            raise g.UserError(f"{Path(self.argv[0]).name} produced more than {limit} bytes of output")
        self.wait()
        return data

    # -- lifecycle --

    def kill(self) -> None:
        if self.p.poll() is None:
            try:
                self.p.kill()
            except OSError:
                pass

    def wait(self) -> int:
        code = self.p.wait()
        self._done.set()
        for stream in (self.p.stdout, self.p.stdin):
            try:
                if stream:
                    stream.close()
            except (BrokenPipeError, OSError):
                pass
        return code

    def error(self) -> str:
        self._err.seek(0)
        text = self._err.read().decode("utf-8", "replace").strip()
        return text[-MAX_STDERR:] if text else "no error output"

    def finish(self, what: str, ctx: g.Context | None = None) -> None:
        """Wait for the exit; a cancel raises `Cancelled`, a failure a user error with ffmpeg's own words."""
        code = self.wait()
        if ctx is not None:
            ctx.check_cancelled()
        if code != 0:
            raise g.UserError(f"{what} failed (exit {code}): {self.error()}")

    def __enter__(self) -> "Proc":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.kill()
        self.wait()
        self._err.close()


def run(argv: list[str], what: str, ctx: g.Context | None = None) -> None:
    """Run a command that reads and writes only files."""
    with Proc(argv, ctx=ctx) as proc:
        proc.finish(what, ctx)


# ---- probing ----


@dataclass
class MediaInfo:
    path: Path
    format_name: str = ""
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    frames: int = 0  # 0 = unknown
    frames_exact: bool = False
    cfr: bool = False  # constant frame rate: r_frame_rate equals avg_frame_rate (a time seek lands on an exact frame)
    video_codec: str = ""
    audio_codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    has_video: bool = False
    has_audio: bool = False
    audio_duration: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def _ratio(text: str | None) -> float:
    try:
        num, _, den = (text or "").partition("/")
        value = float(num) / float(den or 1)
        return value if value > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _num(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if v == v and v != float("inf") else default
    except (TypeError, ValueError):
        return default


def _rotation(stream: dict[str, Any]) -> int:
    for side in stream.get("side_data_list", []) or []:
        if "rotation" in side:
            return int(_num(side["rotation"])) % 360
    return int(_num((stream.get("tags") or {}).get("rotate"))) % 360


def probe(path: Path, ctx: g.Context | None = None) -> MediaInfo:
    """ffprobe JSON, bounded; dimensions are checked against `MAX_SIDE`. A cancel of `ctx` ends ffprobe."""
    check_input(path)
    argv = [find("ffprobe"), "-v", "error", *INPUT_OPTS, "-print_format", "json", "-show_format", "-show_streams", "-i", url(path)]
    with Proc(argv, capture=True, ctx=ctx) as proc:
        raw = proc.read_all(MAX_PROBE_BYTES)
        if ctx is not None:
            ctx.check_cancelled()
        if proc.p.returncode != 0:
            raise g.UserError(f"cannot read {path.name!r} as media: {proc.error()}")
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise g.UserError(f"ffprobe gave no usable answer for {path.name!r}") from exc
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    info = MediaInfo(path=path, format_name=str(fmt.get("format_name", "")), duration=_num(fmt.get("duration")))
    video = next((s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video:
        w, h = int(_num(video.get("width"))), int(_num(video.get("height")))
        if _rotation(video) in (90, 270):
            w, h = h, w
        if not (0 < w <= MAX_SIDE and 0 < h <= MAX_SIDE):
            raise g.UserError(f"{path.name!r} is {w}x{h}; sides must be between 1 and {MAX_SIDE}")
        info.has_video, info.width, info.height = True, w, h
        info.fps = _ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate"))
        r_fps = _ratio(video.get("r_frame_rate"))
        info.cfr = bool(info.fps and r_fps and abs(info.fps - r_fps) <= 1e-3 * r_fps)
        info.video_codec = str(video.get("codec_name", ""))
        vdur = _num(video.get("duration"), info.duration) or info.duration
        nb = int(_num(video.get("nb_frames")))
        if nb > 0:
            info.frames, info.frames_exact = nb, True
        elif info.fps and vdur:
            info.frames = max(round(vdur * info.fps), 1)
        if not info.duration:
            info.duration = vdur
    if audio:
        info.has_audio = True
        info.audio_codec = str(audio.get("codec_name", ""))
        info.sample_rate = int(_num(audio.get("sample_rate")))
        info.channels = int(_num(audio.get("channels")))
        info.audio_duration = _num(audio.get("duration"), info.duration) or info.duration
        if not info.duration:
            info.duration = info.audio_duration
    return info


def count_frames(path: Path, ctx: g.Context | None = None) -> int:
    """The exact number of video frames, by counting packets (demux only, no decode); 0 when ffprobe cannot tell."""
    argv = [find("ffprobe"), "-v", "error", *INPUT_OPTS, "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets",
            "-of", "csv=p=0", "-i", url(check_input(path))]
    with Proc(argv, capture=True, ctx=ctx) as proc:
        raw = proc.read_all(1 << 16)
    if ctx is not None:
        ctx.check_cancelled()
    try:
        return max(int(raw.decode("ascii", "replace").strip().split(",")[0].split()[0]), 0)
    except (ValueError, IndexError):
        return 0


def file_meta(info: MediaInfo, mime: str, **extra: Any) -> dict[str, Any]:
    """`FileValue.meta` keys of contract section 5.1 for a probed file."""
    meta: dict[str, Any] = {"mime": mime, "duration_ms": int(round(info.duration * 1000))}
    if info.has_video:
        meta |= {"width": info.width, "height": info.height, "fps": round(info.fps, 6), "codec": info.video_codec, "has_audio": info.has_audio}
        if info.frames:
            meta["frames"] = info.frames
    if info.has_audio:
        meta |= {"sample_rate": info.sample_rate, "channels": info.channels}
        meta.setdefault("codec", info.audio_codec)
    return meta | extra
