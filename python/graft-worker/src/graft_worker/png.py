"""Minimal PNG writer (RGB8 / RGBA8) for dev tools such as the fake host and the diagnostic output node.
No dependencies beyond the standard library."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


def _chunk(tag: bytes, body: bytes) -> bytes:
    return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))


def encode_png(width: int, height: int, pixels: bytes, channels: int = 3) -> bytes:
    if channels not in (3, 4) or len(pixels) != width * height * channels:
        raise ValueError(f"{len(pixels)} bytes do not fit {width}x{height}x{channels}")
    stride = width * channels
    raw = b"".join(b"\0" + pixels[y * stride : (y + 1) * stride] for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2 if channels == 3 else 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")


def write_png(path: Path, width: int, height: int, pixels: bytes, channels: int = 3) -> Path:
    path.write_bytes(encode_png(width, height, pixels, channels))
    return path
