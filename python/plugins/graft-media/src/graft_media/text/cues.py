"""Subtitle cues from SRT, WebVTT or a JSON list ([{"start": s, "end": s, "text": ...}], seconds), without a dependency."""

from __future__ import annotations

import json
import re

import graft as g

STAMP = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")
ARROW = re.compile(r"(\S+)\s*-->\s*(\S+)")
TAGS = re.compile(r"</?[^>]+>|\{\\[^}]*\}")
BOM = chr(0xFEFF)


def _seconds(stamp: str) -> float:
    m = STAMP.fullmatch(stamp.strip())
    if not m:
        raise g.UserError(f"bad subtitle time {stamp!r} (expected 00:01:02,500 or 01:02.500)")
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000.0


def parse(text: str) -> list[tuple[float, float, str]]:
    """Cues (start s, end s, text) sorted by start. Markup tags are dropped; an empty result is an error."""
    body = text.lstrip(BOM).strip()
    if not body:
        raise g.UserError("no subtitles given")
    cues: list[tuple[float, float, str]] = []
    if body[0] in "[{":
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            raise g.UserError(f"subtitle JSON is not valid: {exc.msg}") from exc
        for item in data.get("cues", data.get("segments", [])) if isinstance(data, dict) else data:
            start = item["start"] if "start" in item else item["start_ms"] / 1000.0
            end = item["end"] if "end" in item else item["end_ms"] / 1000.0
            cues.append((float(start), float(end), str(item["text"]).strip()))
    else:
        for block in re.split(r"\n\s*\n", body.replace("\r\n", "\n").replace("\r", "\n")):
            lines = [ln for ln in block.split("\n") if ln.strip()]
            for k, ln in enumerate(lines):
                m = ARROW.search(ln)
                if m:
                    words = TAGS.sub("", "\n".join(lines[k + 1:])).strip()
                    if words:
                        cues.append((_seconds(m.group(1)), _seconds(m.group(2)), words))
                    break
    cues = sorted((c for c in cues if c[1] > c[0] and c[2]), key=lambda c: c[0])
    if not cues:
        raise g.UserError("no subtitle cues found (expected SRT, WebVTT or a JSON list of start / end / text)")
    return cues
