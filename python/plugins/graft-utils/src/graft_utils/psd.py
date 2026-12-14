"""A small PSD (Photoshop) writer and reader for RGB layers.

Writer: PSD version 1, 8-bit RGB, one pixel layer per image (RGBA channels, ZIP compressed), a composite for viewers that skip layers.
Reader: the same files plus what Photoshop and common tools write: 8 or 16 bit, RGB or grayscale, raw, RLE and ZIP channels. Groups and
adjustment layers have no pixels and are skipped; a file without layers loads its flattened image as one layer.
Layer arrays are `uint8` `[H, W, 4]` (straight alpha).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAX_SIDE = 30000


@dataclass
class PsdLayer:
    name: str
    left: int
    top: int
    rgba: np.ndarray  # [h, w, 4] uint8


def _pascal(name: str) -> bytes:
    raw = name.encode("mac_roman", "replace")[:255]
    data = bytes([len(raw)]) + raw
    return data + b"\0" * (-len(data) % 4)


def _luni(name: str) -> bytes:
    body = struct.pack(">I", len(name)) + name.encode("utf-16-be")
    body += b"\0" * (-len(body) % 4)
    return b"8BIM" + b"luni" + struct.pack(">I", len(body)) + body


def _composite(layers: list[PsdLayer], width: int, height: int) -> np.ndarray:
    """The layers (top first) composited over white as `[H, W, 3]` uint8."""
    canvas = np.ones((height, width, 3), np.float32)
    for layer in reversed(layers):
        h, w = layer.rgba.shape[:2]
        y0, x0 = max(layer.top, 0), max(layer.left, 0)
        y1, x1 = min(layer.top + h, height), min(layer.left + w, width)
        if y1 <= y0 or x1 <= x0:
            continue
        part = layer.rgba[y0 - layer.top : y1 - layer.top, x0 - layer.left : x1 - layer.left].astype(np.float32) / 255.0
        a = part[..., 3:4]
        canvas[y0:y1, x0:x1] = part[..., :3] * a + canvas[y0:y1, x0:x1] * (1.0 - a)
    return (canvas * 255.0 + 0.5).astype(np.uint8)


def write_psd(path, layers: list[PsdLayer], width: int, height: int) -> None:
    """Write `layers` (top layer first, as the Layers panel shows them) to a PSD file of the given canvas size."""
    if not 1 <= width <= MAX_SIDE or not 1 <= height <= MAX_SIDE:
        raise ValueError(f"a PSD canvas is 1..{MAX_SIDE} pixels a side, got {width}x{height}")
    if not layers or len(layers) > 32000:
        raise ValueError("a PSD needs between 1 and 32000 layers")
    records, datas = [], []
    for layer in reversed(layers):  # the file lists the bottom layer first
        h, w = layer.rgba.shape[:2]
        chans = []
        for cid, idx in ((0, 0), (1, 1), (2, 2), (-1, 3)):
            chans.append((cid, struct.pack(">H", 2) + zlib.compress(np.ascontiguousarray(layer.rgba[..., idx]).tobytes(), 6)))
        extra = struct.pack(">II", 0, 0) + _pascal(layer.name) + _luni(layer.name)
        rec = struct.pack(">iiiiH", layer.top, layer.left, layer.top + h, layer.left + w, 4)
        rec += b"".join(struct.pack(">hI", cid, len(d)) for cid, d in chans)
        rec += b"8BIM" + b"norm" + bytes([255, 0, 0, 0]) + struct.pack(">I", len(extra)) + extra
        records.append(rec)
        datas.extend(d for _, d in chans)
    info = struct.pack(">h", len(layers)) + b"".join(records) + b"".join(datas)
    info += b"\0" * (len(info) % 2)
    section = struct.pack(">I", len(info)) + info + struct.pack(">I", 0)  # then an empty global layer mask
    flat = _composite(layers, width, height)
    out = b"8BPS" + struct.pack(">H", 1) + b"\0" * 6 + struct.pack(">HIIHH", 3, height, width, 8, 3)
    out += struct.pack(">I", 0) + struct.pack(">I", 0)  # colour mode data, image resources: none
    out += struct.pack(">I", len(section)) + section
    out += struct.pack(">H", 0) + b"".join(np.ascontiguousarray(flat[..., c]).tobytes() for c in range(3))
    with open(path, "wb") as f:
        f.write(out)


class PsdError(ValueError):
    pass


def _unpackbits(data: bytes, rows: int, width: int, counts: list[int], depth_bytes: int) -> bytes:
    out, pos, rowlen = [], 0, width * depth_bytes
    for n in counts:
        chunk, pos = data[pos : pos + n], pos + n
        row, i = bytearray(), 0
        while i < len(chunk) and len(row) < rowlen:
            c = chunk[i]
            i += 1
            if c < 128:
                row += chunk[i : i + c + 1]
                i += c + 1
            elif c > 128:
                row += chunk[i : i + 1] * (257 - c)
                i += 1
        out.append(bytes(row[:rowlen]).ljust(rowlen, b"\0"))
    return b"".join(out)


def _channel(data: bytes, comp: int, w: int, h: int, depth: int) -> np.ndarray:
    """One decoded channel as `[h, w]` uint8 (16-bit values keep their high byte)."""
    db = depth // 8
    if w == 0 or h == 0:
        return np.zeros((h, w), np.uint8)
    if comp == 0:
        raw = data[: w * h * db]
    elif comp == 1:
        counts = list(struct.unpack(f">{h}H", data[: 2 * h]))
        raw = _unpackbits(data[2 * h :], h, w, counts, db)
    elif comp == 2:
        raw = zlib.decompress(data)
    else:
        raise PsdError("ZIP-with-prediction channels are not supported; save the PSD without prediction or flatten it")
    arr = np.frombuffer(raw, np.uint8)
    if arr.size < w * h * db:
        raise PsdError("the PSD is truncated or damaged")
    if db == 2:
        arr = arr[: w * h * 2].reshape(h, w, 2)[..., 0]
    return arr[: w * h].reshape(h, w)


def read_psd(path) -> tuple[list[PsdLayer], int, int]:
    """Layers (top first) and the canvas size of a PSD file."""
    with open(path, "rb") as f:
        buf = f.read()
    if buf[:4] != b"8BPS":
        raise PsdError("not a PSD file")
    ver, = struct.unpack(">H", buf[4:6])
    if ver != 1:
        raise PsdError("PSB (large document) files are not supported")
    nch, height, width, depth, mode = struct.unpack(">HIIHH", buf[12:26])
    if depth not in (8, 16) or mode not in (1, 3):
        raise PsdError(f"only 8 and 16 bit RGB or grayscale PSD files load (this one is {depth} bit, colour mode {mode})")
    pos = 26
    for _ in range(2):  # colour mode data, image resources
        n, = struct.unpack(">I", buf[pos : pos + 4])
        pos += 4 + n
    n, = struct.unpack(">I", buf[pos : pos + 4])
    pos += 4
    end = pos + n
    layers: list[PsdLayer] = []
    if n:
        li, = struct.unpack(">I", buf[pos : pos + 4])
        p = pos + 4
        if li:
            count, = struct.unpack(">h", buf[p : p + 2])
            p += 2
            recs = []
            for _ in range(abs(count)):
                top, left, bottom, right, nc = struct.unpack(">iiiiH", buf[p : p + 18])
                p += 18
                chans = []
                for _ in range(nc):
                    cid, ln = struct.unpack(">hI", buf[p : p + 6])
                    p += 6
                    chans.append((cid, ln))
                p += 12  # signature, blend key, opacity, clipping, flags, filler
                xl, = struct.unpack(">I", buf[p : p + 4])
                x = buf[p + 4 : p + 4 + xl]
                p += 4 + xl
                ml, = struct.unpack(">I", x[:4])
                q = 4 + ml
                bl, = struct.unpack(">I", x[q : q + 4])
                q += 4 + bl
                name = x[q + 1 : q + 1 + x[q]].decode("mac_roman", "replace")
                q += (1 + x[q] + 3) // 4 * 4
                while q + 12 <= len(x):
                    key, ln = x[q + 4 : q + 8], struct.unpack(">I", x[q + 8 : q + 12])[0]
                    if key == b"luni":
                        k, = struct.unpack(">I", x[q + 12 : q + 16])
                        name = x[q + 16 : q + 16 + 2 * k].decode("utf-16-be", "replace")
                    q += 12 + ln + (ln % 2)
                recs.append((name, top, left, bottom, right, chans))
            for name, top, left, bottom, right, chans in recs:
                w, h = right - left, bottom - top
                planes = {}
                for cid, ln in chans:
                    body = buf[p : p + ln]
                    p += ln
                    if len(body) < 2:
                        continue
                    comp, = struct.unpack(">H", body[:2])
                    if cid in (0, 1, 2, -1) and w > 0 and h > 0:
                        planes[cid] = _channel(body[2:], comp, w, h, depth)
                if not (0 in planes or (mode == 1 and 0 in planes)):
                    continue  # a group marker or an adjustment layer: no pixels
                gray = mode == 1
                r = planes[0]
                rgba = np.empty((h, w, 4), np.uint8)
                rgba[..., 0] = r
                rgba[..., 1] = r if gray else planes.get(1, r)
                rgba[..., 2] = r if gray else planes.get(2, r)
                rgba[..., 3] = planes.get(-1, 255)
                layers.append(PsdLayer(name, left, top, rgba))
            layers.reverse()  # top layer first
    if not layers:  # no layers: the flattened image
        pos = end
        comp, = struct.unpack(">H", buf[pos : pos + 2])
        body = buf[pos + 2 :]
        n_planes = 1 if mode == 1 else 3
        db = depth // 8
        if comp == 0:
            size = width * height * db
            planes = [_channel(body[i * size : (i + 1) * size], 0, width, height, depth) for i in range(n_planes)]
        elif comp == 1:
            counts = struct.unpack(f">{nch * height}H", body[: 2 * nch * height])
            data, off, planes = body[2 * nch * height :], 0, []
            for i in range(n_planes):
                c = list(counts[i * height : (i + 1) * height])
                planes.append(_channel(struct.pack(f">{height}H", *c) + data[off : off + sum(c)], 1, width, height, depth))
                off += sum(c)
        else:
            raise PsdError("this PSD has no layers and its flattened image uses an unsupported compression")
        rgba = np.full((height, width, 4), 255, np.uint8)
        for i in range(3):
            rgba[..., i] = planes[0 if mode == 1 else i]
        layers.append(PsdLayer("Background", 0, 0, rgba))
    return layers, width, height
