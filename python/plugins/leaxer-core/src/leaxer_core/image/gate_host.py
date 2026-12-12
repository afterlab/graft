"""Plumbing shared by the image and tiled-upscale gates: the in-process node host with an output sink, image
file inputs, contact sheets and a PNG chunk dump. Dev tooling; the nodes themselves never import it."""

from __future__ import annotations

import dataclasses
import json
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from leaxer_worker import _protocol as p

from leaxer_core.image.tensors import to_pil
from leaxer_core.tools.node_harness import NodeHost, NodeRun

PLUGIN_ROOT = Path(__file__).resolve().parents[3]


class SinkHost(NodeHost):
    """`NodeHost` whose `run` can hand the node an output sink, as the engine does for output nodes."""

    def run(self, node_id: str, inputs: dict[str, Any], *, sink: p.SinkCtx | None = None, **kw: Any) -> NodeRun:
        if sink is None:
            return super().run(node_id, inputs, **kw)
        real = self.executor.run
        self.executor.run = lambda execute, cancel: real(dataclasses.replace(execute, sink=sink), cancel)
        try:
            return super().run(node_id, inputs, **kw)
        finally:
            self.executor.run = real

    def value(self, desc: p.ValueDesc) -> Any:
        if isinstance(desc.repr, p.ValueReprList):
            return [self.value(item) for item in desc.repr.items]
        if isinstance(desc.repr, p.ValueReprFile):
            return self.file_value(desc.repr.path, desc.ty)
        return super().value(desc)

    @staticmethod
    def file_value(path: str, ty: str) -> Any:
        import leaxer as lx

        return lx.FileValue(path=Path(path), mime=ty[5:-1] if ty.startswith("File<") else "application/octet-stream")

    @staticmethod
    def why(exc: BaseException) -> str:
        """The worker's error message out of a failed run."""
        m = re.search(r"message=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", str(exc))
        return m.group(1)[1:-1] if m else str(exc)[:160]

    @staticmethod
    def file(path: Path, mime: str = "image/png") -> p.ValueDesc:
        return p.ValueDesc(ty=f"File<{mime}>", repr=p.ValueReprInline(value={"path": str(path)}))

    @staticmethod
    def model_file(path: Path, kind: str, name: str | None = None) -> p.ValueDesc:
        return p.ValueDesc(ty=f"ModelFile<{kind}>", repr=p.ValueReprInline(value={"path": str(path), "name": name or path.name, "kind": kind}))


def sheet(cells: list[Image.Image], labels: list[str], *, columns: int, cell: int = 384) -> Image.Image:
    """A labelled contact sheet; every cell is fitted into a `cell` x `cell` square."""
    rows = (len(cells) + columns - 1) // columns
    out = Image.new("RGB", (columns * cell, rows * (cell + 22)), (24, 24, 24))
    draw = ImageDraw.Draw(out)
    for i, (img, label) in enumerate(zip(cells, labels)):
        fit = img.copy()
        fit.thumbnail((cell, cell), Image.Resampling.LANCZOS)
        x, y = (i % columns) * cell, (i // columns) * (cell + 22)
        out.paste(fit, (x + (cell - fit.width) // 2, y + 22))
        draw.text((x + 6, y + 5), label, fill=(235, 235, 235))
    return out


def tensor_sheet(frames: list[torch.Tensor], labels: list[str], *, columns: int, cell: int = 384) -> Image.Image:
    return sheet([to_pil(f) for f in frames], labels, columns=columns, cell=cell)


def png_chunks(path: Path) -> list[tuple[str, int, str]]:
    """`(type, length, note)` for every chunk of a PNG; iTXt notes give the keyword, compression flag and the
    inflated size, with whether the text parses as JSON."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path.name} is not a PNG")
    out, pos = [], 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        kind = data[pos + 4 : pos + 8].decode("ascii")
        body = data[pos + 8 : pos + 8 + length]
        note = ""
        if kind == "iTXt":
            key, rest = body.split(b"\0", 1)
            flag, method = rest[0], rest[1]
            _lang, rest = rest[2:].split(b"\0", 1)
            _tkey, text = rest.split(b"\0", 1)
            raw = zlib.decompress(text) if flag else text
            try:
                json.loads(raw)
                parsed = "valid JSON"
            except ValueError:
                parsed = "not JSON"
            note = f"keyword={key.decode()} compressed={bool(flag)} method={method} stored={len(text)} B inflated={len(raw)} B, {parsed}"
        out.append((kind, length, note))
        pos += 12 + length
    return out


def png_text(path: Path, key: str) -> str:
    """The text of the iTXt chunk `key`."""
    data = path.read_bytes()
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        if data[pos + 4 : pos + 8] == b"iTXt":
            body = data[pos + 8 : pos + 8 + length]
            name, rest = body.split(b"\0", 1)
            if name.decode() == key:
                flag = rest[0]
                _lang, rest = rest[2:].split(b"\0", 1)
                _tkey, text = rest.split(b"\0", 1)
                return (zlib.decompress(text) if flag else text).decode("utf-8")
        pos += 12 + length
    raise KeyError(key)
