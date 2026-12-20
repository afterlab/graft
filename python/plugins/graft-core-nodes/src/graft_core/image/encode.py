"""Writers and colour helpers for deep and tagged image files: 16-bit PNG and TIFF (Pillow writes neither for RGB), DPI,
ICC profiles (embed an sRGB profile on save, convert a tagged file to sRGB on load).

Images are float32 sRGB in 0..1, so a 16-bit file is the float value rounded to 1/65535.
"""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageCms

INCH_PER_METER = 39.37007874015748
_STRIP_BYTES = 8 << 20


def quantize(frame: torch.Tensor, alpha: torch.Tensor | None, bits: int) -> np.ndarray:
    """`[H, W, C]` uint8 or uint16 array (C = 3, or 4 with alpha) from a float frame and optional `[H, W]` alpha."""
    top = 255.0 if bits == 8 else 65535.0
    t = frame.detach().float()
    if alpha is not None:
        t = torch.cat([t, alpha.detach().float().unsqueeze(-1)], dim=-1)
    return (t.clamp(0.0, 1.0) * top + 0.5).to(torch.int32).cpu().numpy().astype(np.uint8 if bits == 8 else np.uint16)


@lru_cache(maxsize=1)
def srgb_profile() -> bytes:
    """An sRGB ICC profile (littlecms's built-in one)."""
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def png16(path: str | Path, pixels: np.ndarray, *, chunks: Iterable[tuple] = (), dpi: int = 0, icc: bytes | None = None) -> None:
    """Write a 16-bit RGB or RGBA PNG. `chunks` are `PngInfo.chunks` tuples (text chunks go before the pixel data)."""
    h, w, c = pixels.shape
    raw = pixels.astype(">u2").view(np.uint8).reshape(h, w * c * 2)
    up = raw.copy()  # filter type 2 (up) on every row, vectorised
    up[1:] -= raw[:-1]
    body = np.concatenate([np.full((h, 1), 2, np.uint8), up], axis=1)

    def chunk(cid: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + cid + data + struct.pack(">I", zlib.crc32(cid + data))

    out = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6 if c == 4 else 2, 0, 0, 0))]
    if icc:
        out.append(chunk(b"iCCP", b"ICC profile\x00\x00" + zlib.compress(icc, 9)))
    if dpi > 0:
        ppm = round(dpi * INCH_PER_METER)
        out.append(chunk(b"pHYs", struct.pack(">IIB", ppm, ppm, 1)))
    out += [chunk(cid, data) for cid, data, after_idat in chunks if not after_idat]
    comp = zlib.compressobj(6)
    idat = comp.compress(body.tobytes()) + comp.flush()
    out.append(chunk(b"IDAT", idat))
    out += [chunk(cid, data) for cid, data, after_idat in chunks if after_idat]
    out.append(chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(b"".join(out))


def tiff(path: str | Path, pixels: np.ndarray, *, dpi: int = 0, icc: bytes | None = None, description: str | None = None, xmp: bytes | None = None) -> None:
    """Write an 8 or 16-bit RGB or RGBA TIFF: little endian, deflate strips, resolution and ICC tags."""
    h, w, c = pixels.shape
    bits = pixels.dtype.itemsize * 8
    data = np.ascontiguousarray(pixels.astype("<u2" if bits == 16 else np.uint8)).reshape(h, -1)
    rows = max(1, _STRIP_BYTES // max(1, data.shape[1]))
    strips = [zlib.compress(data[r:r + rows].tobytes(), 6) for r in range(0, h, rows)]
    # tag: (id, type, count, value bytes); types 1 byte, 2 ascii, 3 short, 4 long, 5 rational, 7 undefined
    extra = bytearray()  # data that does not fit the 4-byte value field, placed after the IFD
    pending: list[tuple[int, int, int, bytes]] = []

    def tag(i: int, t: int, vals: bytes, count: int) -> None:
        pending.append((i, t, count, vals))

    def shorts(*v: int) -> bytes:
        return struct.pack(f"<{len(v)}H", *v)

    tag(256, 4, struct.pack("<I", w), 1)
    tag(257, 4, struct.pack("<I", h), 1)
    tag(258, 3, shorts(*([bits] * c)), c)
    tag(259, 3, shorts(8), 1)
    tag(262, 3, shorts(2), 1)
    if description:
        d = description.encode("utf-8") + b"\x00"
        tag(270, 2, d, len(d))
    tag(273, 4, b"", len(strips))  # offsets, patched below
    tag(277, 3, shorts(c), 1)
    tag(278, 4, struct.pack("<I", rows), 1)
    tag(279, 4, struct.pack(f"<{len(strips)}I", *map(len, strips)), len(strips))
    if dpi > 0:
        tag(282, 5, struct.pack("<II", dpi, 1), 1)
        tag(283, 5, struct.pack("<II", dpi, 1), 1)
    tag(284, 3, shorts(1), 1)
    if dpi > 0:
        tag(296, 3, shorts(2), 1)
    if c == 4:
        tag(338, 3, shorts(2), 1)  # unassociated alpha
    if xmp:
        tag(700, 1, xmp, len(xmp))
    if icc:
        tag(34675, 7, icc, len(icc))
    pending.sort(key=lambda e: e[0])
    ifd_size = 2 + 12 * len(pending) + 4
    base = 8 + ifd_size
    placed: dict[int, int] = {}
    for i, t, count, vals in pending:  # lay the out-of-line values after the IFD
        n = len(vals) if i != 273 else 4 * len(strips)
        if n > 4:
            if len(extra) % 2:
                extra.append(0)
            placed[i] = base + len(extra)
            extra += vals if i != 273 else b"\x00" * n
    strip_start = base + len(extra) + (len(extra) % 2)
    offsets, pos = [], strip_start
    for s in strips:
        offsets.append(pos)
        pos += len(s)
    off_bytes = struct.pack(f"<{len(offsets)}I", *offsets)
    if 273 in placed:
        at = placed[273] - base
        extra[at:at + len(off_bytes)] = off_bytes
    ifd = bytearray(struct.pack("<H", len(pending)))
    for i, t, count, vals in pending:
        if i == 273:
            vals = off_bytes
        field = vals.ljust(4, b"\x00") if len(vals) <= 4 else struct.pack("<I", placed[i])
        ifd += struct.pack("<HHI", i, t, count) + field
    ifd += struct.pack("<I", 0)
    with open(path, "wb") as f:
        f.write(b"II*\x00" + struct.pack("<I", 8) + bytes(ifd) + bytes(extra))
        if len(extra) % 2:
            f.write(b"\x00")
        for s in strips:
            f.write(s)


def to_srgb(img: Image.Image) -> Image.Image:
    """The image converted from its embedded ICC profile to sRGB; unchanged when it has none, is already sRGB or the
    profile is unusable. The result is RGB (or RGBA)."""
    icc = img.info.get("icc_profile")
    if not icc or img.mode not in ("RGB", "RGBA", "L", "LA", "CMYK", "P", "PA"):
        return img
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if "srgb" in (ImageCms.getProfileDescription(src) or "").lower():
            return img
        alpha = img.getchannel("A") if img.mode in ("RGBA", "LA", "PA") else None
        space = src.profile.xcolor_space.strip()
        mode = {"GRAY": "L", "CMYK": "CMYK"}.get(space, "RGB")
        base = img.convert("RGB") if img.mode in ("P", "PA") else img.convert(img.mode.replace("A", "")) if alpha is not None else img
        base = base.convert(mode) if base.mode != mode else base
        out = ImageCms.profileToProfile(base, src, ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")), outputMode="RGB",
                                        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                                        flags=ImageCms.Flags.BLACKPOINTCOMPENSATION)
        if alpha is not None:
            out.putalpha(alpha)
        return out
    except (ImageCms.PyCMSError, OSError, ValueError):
        return img
