"""Frame-numbered file sets: parse a name like `shot.0101.png`, find the rest of the sequence, report gaps."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import graft as g

NAME = re.compile(r"^(?P<pre>.*?)(?P<num>\d+)(?P<ext>\.[^.\\/]+)$")
HASHES = re.compile(r"#+")
PRINTF = re.compile(r"%0?(\d*)d")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp", ".avif"}
MAX_GAP_REPORT = 12


@dataclass
class Sequence:
    folder: Path
    prefix: str
    suffix: str  # includes the dot
    width: int  # digits; 0 = numbers carry no padding
    frames: dict[int, Path]  # frame number -> file

    @property
    def numbers(self) -> list[int]:
        return sorted(self.frames)

    def name(self, number: int) -> str:
        return f"{self.prefix}{number:0{self.width}d}{self.suffix}"


def from_file(path: Path) -> tuple[Path, str, str, int]:
    """`(folder, prefix, suffix, width)` of the sequence a frame file belongs to."""
    m = NAME.match(path.name)
    if m is None:
        raise g.UserError(f"{path.name!r} has no frame number before its extension (like shot.0101.png or shot_0101.png)")
    num = m["num"]
    return path.parent, m["pre"], m["ext"], len(num) if num.startswith("0") and len(num) > 1 else 0


def from_pattern(pattern: str) -> tuple[Path, str, str, int]:
    """A path with #### (width = number of #), %04d or %d where the number goes."""
    path = Path(pattern.strip())
    name = path.name
    if (m := HASHES.search(name)) is not None:
        width = len(m.group(0)) if len(m.group(0)) > 1 else 0
    elif (m := PRINTF.search(name)) is not None:
        width = int(m.group(1) or 0)
    else:
        raise g.UserError(f"pattern {pattern!r} has no frame number: write #### or %04d where it goes (shot.####.png)")
    return path.parent, name[: m.start()], name[m.end():], width


def scan(folder: Path, prefix: str, suffix: str, width: int) -> Sequence:
    if not folder.is_dir():
        raise g.UserError(f"folder {folder.name!r} does not exist")
    rx = re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(suffix)}$", re.IGNORECASE)
    frames: dict[int, Path] = {}
    for p in folder.iterdir():
        m = rx.match(p.name)
        if m is None or not p.is_file():
            continue
        digits = m.group(1)
        if width and len(digits) != width:
            continue
        if not width and len(digits) > 1 and digits.startswith("0"):
            continue
        frames[int(digits)] = p
    if not frames:
        raise g.UserError(f"no files match {prefix}{'#' * (width or 1)}{suffix} in {folder.name!r}")
    return Sequence(folder, prefix, suffix, width, frames)


def missing(numbers: list[int]) -> list[int]:
    """Frame numbers absent between the first and the last."""
    have = set(numbers)
    return [n for n in range(numbers[0], numbers[-1] + 1) if n not in have]


def describe(numbers: list[int]) -> str:
    runs, start, prev = [], numbers[0], numbers[0]
    for n in numbers[1:] + [None]:
        if n is None or n != prev + 1:
            runs.append(str(start) if start == prev else f"{start}-{prev}")
            start = n
        prev = n if n is not None else prev
    shown = ", ".join(runs[:MAX_GAP_REPORT])
    return shown + (f" and {len(runs) - MAX_GAP_REPORT} more" if len(runs) > MAX_GAP_REPORT else "")


def select(seq: Sequence, first: int, last: int, step: int, gaps: str) -> tuple[list[tuple[int, Path]], list[int]]:
    """The files to read as `(frame number, path)` for the range (last 0 = to the end) and every `step`-th number,
    plus the frame numbers that were absent. gaps: error | skip | hold (a missing frame repeats the one before it)."""
    nums = seq.numbers
    lo = max(first, nums[0]) if first > 0 else nums[0]
    hi = min(last, nums[-1]) if last > 0 else nums[-1]
    if hi < lo:
        raise g.UserError(f"the range {first}-{last} holds no frames (the sequence runs {nums[0]}-{nums[-1]})")
    wanted = list(range(lo, hi + 1, max(step, 1)))
    absent = [n for n in wanted if n not in seq.frames]
    if absent and gaps == "error":
        raise g.UserError(f"frames missing from the sequence: {describe(absent)} (set gaps to skip or hold to load it anyway)")
    out: list[tuple[int, Path]] = []
    for n in wanted:
        if n in seq.frames:
            out.append((n, seq.frames[n]))
        elif gaps == "hold" and out:
            out.append((n, out[-1][1]))
        elif gaps == "hold":  # nothing before it to repeat: take the next file
            nxt = next((m for m in wanted if m in seq.frames), None)
            out.append((n, seq.frames[nxt]))
    if not out:
        raise g.UserError("no frames to load in that range")
    return out, absent
