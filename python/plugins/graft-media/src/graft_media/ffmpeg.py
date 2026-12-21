"""ffmpeg and ffprobe for the media nodes. Finding them, starting them and probing a file is the core pack's code
(`graft_core.video.process`, which the toolkit's video reader uses too); here is what only these nodes need of it."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import graft as g

from graft_core.packs import media_process as core

BASE, INPUT_OPTS, MAX_SIDE, MAX_PROBE_BYTES = core.BASE, core.INPUT_OPTS, core.MAX_SIDE, core.MAX_PROBE_BYTES
MediaInfo, Proc, log = core.MediaInfo, core.Proc, core.log
find, url, check_input, seconds, ratio, probe, count_frames = core.find, core.url, core.check_input, core.seconds, core.ratio, core.probe, core.count_frames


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


def run(argv: list[str], what: str, ctx: g.Context | None = None) -> None:
    """Run a command that reads and writes only files."""
    with Proc(argv, ctx=ctx) as proc:
        proc.finish(what, ctx)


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
