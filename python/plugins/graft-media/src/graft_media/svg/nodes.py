"""Load SVG, SVG from text, Preview SVG and Save SVG. The app draws the files (graft.std SVG to PNG makes pictures of them)."""

from __future__ import annotations

from pathlib import Path

import graft as g
from graft import In, Out

from graft_core.toolkit.svg import check_svg, svg_document
from graft_media import sinks

SVG_FILE = "File<image/svg+xml>"
MIME = "image/svg+xml"


def _read(path: Path) -> tuple[bytes, dict]:
    """The bytes of a checked SVG file and the meta a file value carries."""
    if not path.is_file():
        raise g.UserError(f"{path.name!r} does not exist")
    data = path.read_bytes()
    width, height = check_svg(data, repr(path.name))
    meta: dict = {"mime": MIME}
    if width and height:
        meta.update(width=round(width), height=round(height))
    return data, meta


def _temp(ctx: g.Context, data: bytes, role: str | None = None) -> g.FileValue:
    path = ctx.temp_path(".svg")
    path.write_bytes(data)
    _, meta = _read(path)
    if role:
        meta["role"] = role
    return ctx.emit_file(path, MIME, meta=meta)


@g.node(
    id="LoadSVG",
    version="1.0",
    title="Load SVG",
    category="image/io",
    keywords=["svg file", "vector", "open svg", "import svg"],
    description="Open an SVG file. It is checked to be well-formed SVG (entity declarations are refused); scripts are never run "
                "and nothing outside the file is loaded.",
    inputs=[In("file", SVG_FILE, widget=g.w.file(".svg"), extensions=["svg"])],
    outputs=[Out("file", SVG_FILE)],
    device="cpu",
)
def load_svg(ctx: g.Context, *, file) -> dict:
    path = Path(file.path)
    _, meta = _read(path)
    return {"file": ctx.emit_file(path, MIME, meta=meta)}


@g.node(
    id="SVGFromText",
    version="1.0",
    title="SVG from text",
    category="image/io",
    keywords=["string to svg", "model svg", "text to svg", "vector"],
    description="Make an SVG file of the first <svg>…</svg> in a text, as a language model writes it (code fences and prose around "
                "it are left out; the SVG namespace is added when it is missing).",
    inputs=[In("text", "String", multiline=True, description="Text holding an <svg>…</svg>.")],
    outputs=[Out("file", SVG_FILE)],
    device="cpu",
)
def svg_from_text(ctx: g.Context, *, text) -> dict:
    return {"file": _temp(ctx, svg_document(text).encode("utf-8"))}


@g.node(
    id="PreviewSVG",
    version="1.0",
    title="Preview SVG",
    category="preview",
    keywords=["show svg", "view svg", "vector viewer"],
    description="Show an SVG in the viewer: zoom, pan, its source, and Save as SVG or PNG. Nothing is written to the output folder.",
    inputs=[In("file", SVG_FILE)],
    outputs=[Out("file", SVG_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
    writes="session",
)
def preview_svg(ctx: g.Context, *, file) -> dict:
    data, _ = _read(Path(file.path))
    return {"file": _temp(ctx, data, role="preview")}


@g.node(
    id="SaveSVG",
    version="1.0",
    title="Save SVG",
    category="image/io",
    keywords=["write svg", "export svg", "save vector"],
    description="Write an SVG to `<prefix>_NNNNN.svg` in the output folder; a file that is not valid SVG is refused.",
    inputs=[
        In("file", SVG_FILE),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        sinks.SAVE_FOLDER,
    ],
    outputs=[Out("file", SVG_FILE)],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_svg(ctx: g.Context, *, file, filename_prefix, folder="") -> dict:
    data, meta = _read(Path(file.path))
    path = sinks.output_path(ctx, "SaveSVG", filename_prefix, "svg")
    path.write_bytes(data)
    return {"file": ctx.emit_file(path, MIME, meta=meta)}
