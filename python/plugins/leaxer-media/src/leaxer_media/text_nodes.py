"""LoadText: a text file and/or pasted text, as one string and as a list of lines."""

from __future__ import annotations

from pathlib import Path

import leaxer as lx
from leaxer import In, Out

TEXT_EXTENSIONS = ["txt", "md", "json", "csv"]
MAX_BYTES = 8 * 1024 * 1024  # a text input this large is not text a prompt or a list node wants
BOMS = [(b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")]


def read_text(path: Path, encoding: str) -> str:
    """The file as text; `auto` honours a BOM, then tries UTF-8, then falls back to Latin-1 (which decodes any bytes)."""
    if not path.is_file():
        raise lx.UserError(f"text file {path.name!r} does not exist")
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise lx.UserError(f"text file {path.name!r} is {size // 1024} KiB; the limit is {MAX_BYTES // 1024} KiB")
    raw = path.read_bytes()
    if encoding == "auto":
        for mark, name in BOMS:
            if raw.startswith(mark):
                return raw.decode(name)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")
    try:
        return raw.decode({"utf-8": "utf-8-sig"}.get(encoding, encoding))
    except UnicodeDecodeError as exc:
        raise lx.UserError(f"{path.name!r} is not valid {encoding}: {exc.reason} at byte {exc.start}") from exc


def split_lines(text: str, skip_empty: bool, comment_prefix: str) -> list[str]:
    """Lines of `text`; comment lines (first non-blank characters equal the prefix) and, with skip_empty, blank lines are dropped."""
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if comment_prefix and stripped.startswith(comment_prefix):
            continue
        if skip_empty and not stripped:
            continue
        out.append(line)
    return out


def _text_widget() -> dict:
    make = getattr(lx.w, "text_file", None)
    return make(*TEXT_EXTENSIONS) if make else lx.w.file(*TEXT_EXTENSIONS)


@lx.node(
    id="LoadText",
    version="1.0",
    title="Load text",
    category="media",
    description="Read a text file (txt, md, json, csv) and/or pasted text. The text output is the file's text, then the pasted text after a "
                "newline; at least one of the two must be given. The lines output splits it into lines, dropping comment lines "
                "(starting with the comment prefix) and, when skip_empty is on, blank lines.",
    inputs=[
        In("file", "File<text/*>", optional=True, widget=_text_widget(), extensions=TEXT_EXTENSIONS),
        In("text", "String", optional=True, multiline=True, description="Pasted text, appended after the file's text."),
        In("skip_empty", "Bool", default=True, description="Drop blank lines from the lines output."),
        In("comment_prefix", "String", default="#", description="Lines starting with this are dropped from the lines output; empty keeps them."),
        In("encoding", "String", default="auto", choices=["auto", "utf-8", "utf-16", "latin-1"], advanced=True),
    ],
    outputs=[Out("text", "String"), Out("lines", "List<String>")],
    device="cpu",
)
def load_text(ctx: lx.Context, *, file, text, skip_empty, comment_prefix, encoding) -> dict:
    parts = []
    if file is not None:
        parts.append(read_text(Path(file.path), encoding))
    if text:
        parts.append(text)
    if not parts:
        raise lx.UserError("input.required: LoadText needs a file or pasted text; set `file` or `text`")
    joined = "\n".join(parts)
    return {"text": joined, "lines": split_lines(joined, bool(skip_empty), comment_prefix or "")}
