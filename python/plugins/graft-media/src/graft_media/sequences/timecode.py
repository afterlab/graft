"""SMPTE timecode (non-drop and drop-frame) and the timecode / reel name tags of video files."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import graft as g

from graft_media import ffmpeg as ff

TC = re.compile(r"^\s*(\d{1,2})[:;.](\d{1,2})[:;.](\d{1,2})([:;.])(\d{1,3})\s*$")


def nominal(fps: float) -> int:
    return max(1, round(fps))


def is_drop_rate(fps: float) -> bool:
    return abs(fps - 30000 / 1001) < 0.01 or abs(fps - 60000 / 1001) < 0.02


def drop_count(fps: float) -> int:
    return 4 if nominal(fps) == 60 else 2  # frame numbers skipped each minute (except every tenth)


def to_timecode(frame: int, fps: float, drop: bool = False) -> str:
    """Timecode of a frame count. Drop-frame needs 29.97 or 59.94 (it keeps the clock in step with the wall clock)."""
    base = nominal(fps)
    n = max(int(frame), 0)
    if drop:
        if not is_drop_rate(fps):
            raise g.UserError(f"drop-frame timecode is for 29.97 and 59.94 fps, not {fps:g}")
        d = drop_count(fps)
        per_min = base * 60 - d
        per_10min = base * 600 - 9 * d
        tens, rest = divmod(n, per_10min)
        n += 9 * d * tens + (d * ((rest - d) // per_min) if rest >= d else 0)
    h, m, s, f = n // (base * 3600), n // (base * 60) % 60, n // base % 60, n % base
    return f"{h:02d}:{m:02d}:{s:02d}{';' if drop else ':'}{f:02d}"


def parse(text: str, fps: float) -> tuple[int, bool]:
    """`(frame count, drop-frame)` of a timecode; a ';' or '.' before the frames means drop-frame."""
    m = TC.match(text or "")
    if m is None:
        raise g.UserError(f"timecode {text!r} is not hh:mm:ss:ff (use ; before ff for drop-frame)")
    h, mi, s, sep, f = int(m[1]), int(m[2]), int(m[3]), m[4], int(m[5])
    base = nominal(fps)
    if f >= base or mi >= 60 or s >= 60:
        raise g.UserError(f"timecode {text!r} does not exist at {fps:g} fps (frames run 0-{base - 1})")
    drop = sep in ";."
    total = (h * 3600 + mi * 60 + s) * base + f
    if drop:
        if not is_drop_rate(fps):
            raise g.UserError(f"drop-frame timecode is for 29.97 and 59.94 fps, not {fps:g}")
        d = drop_count(fps)
        if mi % 10 and s == 0 and f < d:
            raise g.UserError(f"timecode {text!r} is a dropped frame number (frames 0-{d - 1} do not exist at the start of minute {mi})")
        total_min = h * 60 + mi
        total -= d * (total_min - total_min // 10)
    return total, drop


@dataclass
class ClipTags:
    timecode: str = ""
    reel: str = ""
    fps: float = 0.0


def read_tags(path: Path, ctx: g.Context | None = None) -> ClipTags:
    """Timecode and reel name from the container and stream tags (and a QuickTime timecode track) of a file."""
    argv = [ff.find("ffprobe"), "-v", "error", *ff.INPUT_OPTS, "-print_format", "json", "-show_format", "-show_streams", "-i", ff.url(ff.check_input(path))]
    with ff.Proc(argv, capture=True, ctx=ctx) as proc:
        raw = proc.read_all(ff.MAX_PROBE_BYTES)
        if ctx is not None:
            ctx.check_cancelled()
        if proc.p.returncode != 0:
            raise g.UserError(f"cannot read {path.name!r} as media: {proc.error()}")
    data = json.loads(raw)
    tags = ClipTags()
    scopes = [s.get("tags") or {} for s in data.get("streams") or []] + [(data.get("format") or {}).get("tags") or {}]
    for s in data.get("streams") or []:
        if s.get("codec_type") == "video" and not tags.fps:
            tags.fps = ff._ratio(s.get("avg_frame_rate")) or ff._ratio(s.get("r_frame_rate"))
    for t in scopes:
        low = {str(k).lower(): str(v) for k, v in t.items()}
        tags.timecode = tags.timecode or low.get("timecode", "")
        tags.reel = tags.reel or low.get("reel_name", "") or low.get("reel", "")
    return tags


def clean_reel(text: str) -> str:
    return re.sub(r"[\x00-\x1f]", "", text or "").strip()[:64]
