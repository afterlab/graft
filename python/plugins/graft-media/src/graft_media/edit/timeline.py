"""Timeline export written directly: OpenTimelineIO JSON (.otio) and CMX 3600 EDL (.edl). No dependency.

One video track of back-to-back clips; a transition of n frames is a dissolve centred on the cut (the clips keep their
length, the NLE needs handles). Media references carry the file name only, never a folder."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Clip:
    name: str
    frames: int  # clip length in frames
    start: int = 0  # first frame inside the source media
    url: str | None = None  # source file name (no folder); None = a generated clip with no file
    source_frames: int | None = None  # length of the whole source, when known


def rt(value: float, rate: float) -> dict:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": float(value)}


def time_range(start: float, duration: float, rate: float) -> dict:
    return {"OTIO_SCHEMA": "TimeRange.1", "duration": rt(duration, rate), "start_time": rt(start, rate)}


def to_otio(clips: list[Clip], fps: float, name: str, transition: int = 0) -> str:
    children: list[dict] = []
    for i, c in enumerate(clips):
        if i and transition > 0:
            half = transition / 2
            children.append({"OTIO_SCHEMA": "Transition.1", "name": "Cross Dissolve", "transition_type": "SMPTE_Dissolve",
                             "in_offset": rt(half, fps), "out_offset": rt(transition - half, fps), "metadata": {}})
        if c.url:
            ref: dict = {"OTIO_SCHEMA": "ExternalReference.1", "name": c.url, "target_url": c.url, "metadata": {},
                         "available_range": time_range(0, c.source_frames or (c.start + c.frames), fps)}
        else:
            ref = {"OTIO_SCHEMA": "MissingReference.1", "name": c.name, "metadata": {}, "available_range": None}
        children.append({"OTIO_SCHEMA": "Clip.2", "name": c.name, "source_range": time_range(c.start, c.frames, fps),
                         "media_references": {"DEFAULT_MEDIA": ref}, "active_media_reference_key": "DEFAULT_MEDIA",
                         "effects": [], "markers": [], "enabled": True, "metadata": {}})
    track = {"OTIO_SCHEMA": "Track.1", "name": "V1", "kind": "Video", "source_range": None, "children": children,
             "effects": [], "markers": [], "enabled": True, "metadata": {}}
    stack = {"OTIO_SCHEMA": "Stack.1", "name": "tracks", "source_range": None, "children": [track], "effects": [], "markers": [],
             "enabled": True, "metadata": {}}
    doc = {"OTIO_SCHEMA": "Timeline.1", "name": name, "global_start_time": None, "tracks": stack, "metadata": {}}
    return json.dumps(doc, indent=2) + "\n"


def timecode(frame: int, fps: float) -> str:
    """Non-drop timecode at the nominal (rounded) rate; 29.97 and 59.94 counts are written as 30 and 60."""
    base = max(1, round(fps))
    f = int(frame)
    return f"{f // (base * 3600):02d}:{f // (base * 60) % 60:02d}:{f // base % 60:02d}:{f % base:02d}"


def reel_name(c: Clip) -> str:
    if not c.url:
        return "AX"
    stem = re.sub(r"[^A-Za-z0-9]", "", Path(c.url).stem).upper()
    return (stem[:8] or "AX").ljust(8)


def to_edl(clips: list[Clip], fps: float, name: str, transition: int = 0, record_start: int | None = None) -> str:
    """CMX 3600: a cut is one event; a dissolve is the outgoing clip held at the cut plus an incoming event with D <frames> that
    starts at the cut (the EDL convention)."""
    base = max(1, round(fps))
    rec = base * 3600 if record_start is None else record_start  # 01:00:00:00
    title = re.sub(r"\s+", " ", name).strip() or "Timeline"
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    n = 0

    def event(c: Clip, kind: str, s_in: int, s_out: int, r_in: int, r_out: int, dur: int = 0, comment: bool = True, same: bool = False) -> None:
        nonlocal n
        n += 0 if same else 1
        trans = f"{kind:<3}{dur:03d}" if kind == "D" else f"{kind:<3}   "
        lines.append(f"{n:03d}  {reel_name(c):<8} V     {trans} {timecode(s_in, fps)} {timecode(s_out, fps)} {timecode(r_in, fps)} {timecode(r_out, fps)}")
        if comment:
            lines.append(f"* FROM CLIP NAME: {c.name}")

    pos = rec
    for i, c in enumerate(clips):
        end = pos + c.frames
        if i and transition > 0:
            prev = clips[i - 1]
            cut = pos
            # outgoing clip is held at the cut, the incoming clip dissolves in over `transition` frames
            event(prev, "C", prev.start + prev.frames, prev.start + prev.frames, cut, cut, comment=False)
            event(c, "D", c.start, c.start + c.frames, cut, end, dur=transition, same=True)
        else:
            event(c, "C", c.start, c.start + c.frames, pos, end)
        pos = end
    return "\n".join(lines) + "\n"
