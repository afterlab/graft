"""Subtitle cues as plain data, and SRT and WebVTT text <-> cues.

A cue is {"start": s, "end": s, "text": str} and, when word timing is known, "words": [{"start", "end", "text"}].
Between nodes a list of cues travels as one JSON string (dumps / loads), the same shape Whisper writes.
"""

from __future__ import annotations

import json
import re
from typing import Any

MAX_CUES = 100_000
_TIME = r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})"
_TIMING = re.compile(rf"^\s*{_TIME}\s*-->\s*{_TIME}")
_TAGS = re.compile(r"<[^>]*>")
_BOM = chr(0xFEFF)


class SubtitleError(ValueError):
    pass


def _seconds(h: str | None, m: str, s: str, ms: str) -> float:
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def _cue(start: float, end: float, text: str) -> dict[str, Any]:
    return {"start": round(start, 3), "end": round(max(end, start), 3), "text": text}


def parse(text: str) -> list[dict[str, Any]]:
    """Cues of an SRT or WebVTT text (the format is detected). Cue ids, NOTE/STYLE/REGION blocks, cue settings and
    markup tags are dropped."""
    text = text.lstrip(_BOM).replace("\r\n", "\n").replace("\r", "\n")
    cues: list[dict[str, Any]] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        at = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if at is None:
            continue
        m = _TIMING.match(lines[at])
        if not m:
            raise SubtitleError(f"cannot read the time line {lines[at].strip()!r}")
        body = "\n".join(ln.strip() for ln in lines[at + 1:]).strip()
        cues.append(_cue(_seconds(*m.groups()[0:4]), _seconds(*m.groups()[4:8]), _TAGS.sub("", body)))
        if len(cues) > MAX_CUES:
            raise SubtitleError(f"more than {MAX_CUES} cues")
    return cues


def _stamp(t: float, comma: bool) -> str:
    ms = max(int(round(t * 1000)), 0)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{',' if comma else '.'}{ms:03d}"


def _clean(text: str) -> str:
    return "\n".join(ln.strip() for ln in str(text).splitlines() if ln.strip())


def format_cues(cues: list[dict[str, Any]], fmt: str) -> str:
    """SRT (fmt "srt") or WebVTT (fmt "vtt") text; cues with no text are skipped."""
    if fmt not in ("srt", "vtt"):
        raise SubtitleError(f"format must be srt or vtt, got {fmt!r}")
    out = ["WEBVTT", ""] if fmt == "vtt" else []
    n = 0
    for c in cues:
        body = _clean(c.get("text", ""))
        if not body:
            continue
        n += 1
        if fmt == "vtt":
            body = body.replace("&", "&amp;").replace("<", "&lt;")
        else:
            out.append(str(n))
        out += [f"{_stamp(c['start'], fmt == 'srt')} --> {_stamp(c['end'], fmt == 'srt')}", body, ""]
    return "\n".join(out)


def dumps(cues: list[dict[str, Any]]) -> str:
    return json.dumps(cues, ensure_ascii=False)


def loads(text: str) -> list[dict[str, Any]]:
    """Cues from the JSON string nodes pass around; an SRT or WebVTT text is accepted too."""
    s = text.strip()
    if not s:
        raise SubtitleError("the subtitles are empty")
    if s[0] not in "[{":
        return parse(s)
    try:
        data = json.loads(s)
    except ValueError as exc:
        raise SubtitleError(f"the subtitles are not valid JSON: {exc}") from exc
    if isinstance(data, dict):
        data = data.get("segments", data.get("cues"))
    if not isinstance(data, list):
        raise SubtitleError("the subtitles must be a list of cues")
    out = []
    for i, c in enumerate(data):
        try:
            cue = _cue(float(c["start"]), float(c["end"]), str(c["text"]))
        except (KeyError, TypeError, ValueError):
            raise SubtitleError(f"cue {i + 1} needs numeric start and end and a text") from None
        if c.get("words"):
            cue["words"] = c["words"]
        out.append(cue)
    return out


def shift(cues: list[dict[str, Any]], offset: float) -> list[dict[str, Any]]:
    """Every time moved by offset seconds; cues that end before 0 are dropped, the rest start at 0 at the earliest."""
    out = []
    for c in cues:
        end = c["end"] + offset
        if end <= 0:
            continue
        n = dict(c, start=round(max(c["start"] + offset, 0.0), 3), end=round(end, 3))
        if c.get("words"):
            n["words"] = [dict(w, start=round(max(w["start"] + offset, 0.0), 3), end=round(w["end"] + offset, 3)) for w in c["words"]]
        out.append(n)
    return out
