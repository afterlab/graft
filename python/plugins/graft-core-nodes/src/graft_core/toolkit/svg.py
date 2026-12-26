"""SVG text as a model writes it or a file holds it: found, checked as XML and made a file of its own. Used by
graft.media's SVG nodes and by the models that write SVG. Provisional."""

from __future__ import annotations

import re
from xml.parsers import expat

import graft as g

__all__ = []
PROVISIONAL = ("check_svg", "extract_svg", "svg_document")

MAX_BYTES = 16 * 1024 * 1024
MAX_ELEMENTS = 100_000
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

# Comments and CDATA are skipped over; an svg tag may hold ">" inside a quoted value.
_TOKEN = re.compile(r"""<!--.*?-->|<!\[CDATA\[.*?\]\]>|<(/?)svg(?=[\s/>])((?:[^<>"']|"[^"]*"|'[^']*')*)>""", re.DOTALL)


def extract_svg(text: str) -> str | None:
    """The first complete `<svg>…</svg>` in `text` (nested svg elements included), or None when there is none."""
    start, depth = None, 0
    for found in _TOKEN.finditer(text):
        closing, rest = found.group(1), found.group(2)
        if closing is None:
            continue  # a comment or CDATA
        if closing:
            if depth:
                depth -= 1
                if not depth:
                    return text[start:found.end()]
        elif rest.rstrip().endswith("/"):
            if not depth:
                return found.group(0)
        else:
            if not depth:
                start = found.start()
            depth += 1
    return None


def check_svg(data: bytes, what: str = "the SVG") -> tuple[float | None, float | None]:
    """Refuse data that is not a well-formed SVG document (or declares entities, or is too large); returns the size it states."""
    if len(data) > MAX_BYTES:
        raise g.UserError(f"{what} is larger than {MAX_BYTES // (1024 * 1024)} MB")
    root: list[tuple[str, dict[str, str]]] = []
    count = 0

    def start(name: str, attributes: dict[str, str]) -> None:
        nonlocal count
        count += 1
        if count > MAX_ELEMENTS:
            raise g.UserError(f"{what} has more than {MAX_ELEMENTS} elements")
        if not root:
            root.append((name, attributes))

    def entity(*_: object) -> None:
        raise g.UserError(f"{what} declares XML entities, which are not accepted")

    parser = expat.ParserCreate()
    parser.StartElementHandler = start
    parser.EntityDeclHandler = entity
    try:
        parser.Parse(data, True)
    except expat.ExpatError as exc:
        raise g.UserError(f"{what} is not valid XML: {exc}") from exc
    name, attributes = root[0]
    if name.rsplit(":", 1)[-1] != "svg":
        raise g.UserError(f"{what} is not an SVG: its first element is <{name}>")
    return _size(attributes)


def _size(attributes: dict[str, str]) -> tuple[float | None, float | None]:
    """The width and height in pixels the root element states, else its view box."""

    def pixels(value: str | None) -> float | None:
        found = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)(px)?\s*", value or "")
        return float(found.group(1)) if found else None

    width, height = pixels(attributes.get("width")), pixels(attributes.get("height"))
    box = attributes.get("viewBox", "").replace(",", " ").split()
    if (width is None or height is None) and len(box) == 4:
        try:
            width, height = width or float(box[2]), height or float(box[3])
        except ValueError:
            pass
    return width, height


def svg_document(text: str) -> str:
    """The first `<svg>…</svg>` of `text` as a document of its own: the namespaces it uses are declared, and it is checked."""
    found = extract_svg(text)
    if found is None:
        raise g.UserError("the text holds no complete <svg>…</svg>")
    tag = _TOKEN.match(found)
    head = tag.group(2) if tag else ""
    missing = ""
    if not re.search(r"\sxmlns\s*=", head):
        missing += f' xmlns="{SVG_NS}"'
    if "xlink:" in found and not re.search(r"\sxmlns:xlink\s*=", head):
        missing += f' xmlns:xlink="{XLINK_NS}"'
    document = f"<svg{missing}{found[4:]}" if missing else found
    check_svg(document.encode("utf-8"))
    return document
