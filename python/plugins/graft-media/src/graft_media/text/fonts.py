"""Font lookup: the bundled Inter (assets/fonts, SIL OFL) plus every .ttf / .otf / .ttc under an optional folder."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import graft as g
from PIL import ImageFont

EXTENSIONS = {".ttf", ".otf", ".ttc"}
MAX_FILES = 2000
BUNDLED = {"inter": "Inter-Regular.ttf", "inter regular": "Inter-Regular.ttf", "inter medium": "Inter-Medium.ttf",
           "inter semibold": "Inter-SemiBold.ttf", "inter semi bold": "Inter-SemiBold.ttf"}


@cache
def bundled_dir() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        path = parent / "assets" / "fonts"
        if (path / "Inter-Regular.ttf").is_file():
            return path
    return None


@cache
def _names(path: str, mtime: float) -> list[str]:
    """Lowercase names a font file answers to: its file stem, its family, and "family style"."""
    names = [Path(path).stem.lower()]
    try:
        family, style = ImageFont.truetype(path, 12).getname()
        names += [f"{family} {style}".lower(), family.lower() if style.lower() in ("regular", "book", "roman") else ""]
    except OSError:
        pass
    return [n for n in dict.fromkeys(names) if n]


def scan(folder: str) -> dict[str, Path]:
    """name -> file for every font in the folder (first file wins a name); an empty folder string finds nothing."""
    found: dict[str, Path] = {}
    if not folder or not folder.strip():
        return found
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise g.UserError(f"fonts_folder {folder!r} is not a folder")
    files = [p for p in sorted(root.rglob("*")) if p.suffix.lower() in EXTENSIONS and p.is_file()][:MAX_FILES]
    for p in files:
        for name in _names(str(p), p.stat().st_mtime):
            found.setdefault(name, p)
    return found


def available(folder: str) -> list[str]:
    """Display names: the bundled Inter faces, then one entry per font file in the folder."""
    names = ["Inter", "Inter Medium", "Inter SemiBold"] if bundled_dir() else []
    seen = set()
    for p in scan(folder).values():
        if p not in seen:
            seen.add(p)
            names.append(p.stem)
    return names


def resolve(font: str, folder: str) -> Path | None:
    """The file for a font name: the folder first (so a user's Inter wins), then the bundled faces; None = Pillow's built-in font."""
    key = (font or "Inter").strip().lower()
    found = scan(folder)
    if key in found:
        return found[key]
    direct = Path(font).expanduser() if font else None
    if direct is not None and direct.suffix.lower() in EXTENSIONS and direct.is_file():
        return direct
    if key in BUNDLED:
        root = bundled_dir()
        return None if root is None else root / BUNDLED[key]
    raise g.UserError(f"font {font!r} not found. Available: {', '.join(available(folder)) or 'none (set fonts_folder)'}")


@cache
def _load(path: str | None, size: int):
    if path is None:
        return ImageFont.load_default(size)
    return ImageFont.truetype(path, size)


def load(font: str, folder: str, size: int):
    p = resolve(font, folder)
    return _load(None if p is None else str(p), max(4, int(size)))
