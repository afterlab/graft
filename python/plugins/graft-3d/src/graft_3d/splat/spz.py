"""SPZ, Niantic's compressed splat format (github.com/nianticlabs/spz, MIT): a gzip stream of a 16-byte header (magic `NGSP`,
version, count, SH degree, fractional bits of the positions, flags; 0x1 = antialiased) and then, column by column, 24-bit
fixed-point positions (float16 in version 1), opacities as sigmoid * 255, colours as `sh0 * 0.15 * 255 + 127.5`, scales as
`(log + 10) * 16`, rotations (version 3: the three smallest components of the quaternion in 9 bits each plus the index of the
largest; versions 1 and 2: x, y, z with w >= 0, as `(q + 1) * 127.5`), then the higher spherical harmonics as `sh * 128 + 128`
(coefficient by coefficient, colour innermost).

SPZ stores OpenGL axes (x right, y up, z back): a splat in OpenCV axes is turned before it is written, and every SPZ reads as OpenGL
with +y up. Graft reads versions 1 to 3 and writes version 3 with Niantic's quantisation (12 fractional bits where the scene fits,
5 bits for the first SH band and 4 for the others), so a round trip is equal within it. Files are untrusted: the stream is read
only up to the length its header promises, and that length is bounded (`MAX_BYTES`, `MAX_RATIO`).
"""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import numpy as np
import torch

from graft_3d.splat.value import SH_REST, Splat

MAGIC = 0x5053474E
VERSIONS = (1, 2, 3)
WRITE_VERSION = 3
MAX_COUNT = 50_000_000
# An SPZ that holds more than this is refused: 50 million Gaussians without higher bands, 16 million with all of them.
MAX_BYTES = 1 << 30
# Past SMALL_BYTES an SPZ may hold this many times its own size. Real scans hold 2 to 5 times it.
MAX_RATIO = 200
SMALL_BYTES = 64 << 20
COLOR_SCALE = 0.15
FLAG_ANTIALIASED = 0x1
SH1_BITS, SH_REST_BITS = 5, 4


class SpzError(ValueError):
    """A file that is not an SPZ Graft reads; the message is a sentence for the person."""


def _round(x: np.ndarray) -> np.ndarray:
    """Halves away from zero, as C's round (and Rust's) does; NumPy's own rounds them to even."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(_round(x), 0, 255).astype(np.uint8)


def _quantize_sh(x: np.ndarray, bucket: int) -> np.ndarray:
    q = _round(x * 128.0 + 128.0).astype(np.int64)
    q = (q + bucket // 2) // bucket * bucket
    return np.clip(q, 0, 255).astype(np.uint8)


def _smallest_three(q: np.ndarray) -> np.ndarray:
    """Quaternions x, y, z, w to SPZ version 3's 4 bytes: index of the largest component, then the other three as sign and 9 bits."""
    largest = np.abs(q).argmax(axis=1)
    negate = q[np.arange(len(q)), largest] < 0
    comp = largest.astype(np.uint32)
    mask = (1 << 9) - 1
    for i in range(4):
        other = largest != i
        negbit = ((q[:, i] < 0) ^ negate).astype(np.uint32)
        mag = (np.float32(mask) * (np.abs(q[:, i]) / np.float32(math.sqrt(0.5))) + np.float32(0.5)).astype(np.uint32)
        comp = np.where(other, (comp << 10) | (negbit << 9) | np.minimum(mag, mask), comp)
    return comp.astype("<u4").view(np.uint8).reshape(-1, 4)


def _unpack_smallest_three(raw: np.ndarray) -> np.ndarray:
    comp = raw.astype(np.uint32)
    comp = comp[:, 0] | (comp[:, 1] << 8) | (comp[:, 2] << 16) | (comp[:, 3] << 24)
    largest = comp >> 30
    mask = (1 << 9) - 1
    q = np.zeros((len(raw), 4), np.float32)
    total = np.zeros(len(raw), np.float32)
    for i in (3, 2, 1, 0):
        other = largest != i
        mag = (comp & mask).astype(np.float32)
        neg = (comp >> 9) & 1
        value = np.float32(math.sqrt(0.5)) * mag / np.float32(mask)
        value = np.where(neg == 1, -value, value)
        q[:, i] = np.where(other, value, 0.0)
        total += np.where(other, value * value, 0.0)
        comp = np.where(other, comp >> 10, comp)
    q[np.arange(len(raw)), largest] = np.sqrt(np.maximum(0.0, 1.0 - total))
    return q


def _fractional_bits(means: np.ndarray) -> int:
    """12 bits (Niantic's choice, a quarter millimetre in metres) unless the scene reaches past what 24 bits then hold."""
    reach = float(np.abs(means).max()) if means.size else 0.0
    whole = math.ceil(math.log2(reach + 1.0)) + 1 if reach > 0 else 1
    return max(0, min(12, 23 - whole))


def encode(splat: Splat) -> bytes:
    s = splat.with_axes("opengl")
    n, k = s.count, s.shN.shape[1]
    means = s.means.numpy()
    bits = _fractional_bits(means)
    fixed = _round(means.astype(np.float64) * (1 << bits)).astype(np.int64).reshape(-1)
    if fixed.size and int(np.abs(fixed).max()) >= 1 << 23:
        raise SpzError(f"the scene reaches {float(np.abs(means).max()):g} units from its origin, more than SPZ's 24-bit positions hold")
    positions = np.stack([fixed & 0xFF, (fixed >> 8) & 0xFF, (fixed >> 16) & 0xFF], axis=1).astype(np.uint8)
    alphas = _u8(torch.sigmoid(s.opacities).numpy() * 255.0)
    colors = _u8(s.sh0.numpy() * (COLOR_SCALE * 255.0) + 0.5 * 255.0)
    scales = _u8((s.scales.numpy() + 10.0) * 16.0)
    q = s.quats.numpy()
    rotations = _smallest_three(np.concatenate([q[:, 1:], q[:, :1]], axis=1))
    sh = np.zeros((n, k, 3), np.uint8)
    if k:
        shN = s.shN.numpy()
        sh[:, :3] = _quantize_sh(shN[:, :3], 1 << (8 - SH1_BITS))
        sh[:, 3:] = _quantize_sh(shN[:, 3:], 1 << (8 - SH_REST_BITS))
    flags = FLAG_ANTIALIASED if s.antialiased else 0
    degree = {v: d for d, v in SH_REST.items()}[k]
    header = struct.pack("<IIIBBBB", MAGIC, WRITE_VERSION, n, degree, bits, flags, 0)
    body = b"".join(a.tobytes() for a in (positions, alphas, colors, scales, rotations, sh))
    return gzip.compress(header + body, mtime=0)


def write_spz(splat: Splat, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode(splat))
    return path


def decode(raw: bytes, name: str) -> Splat:
    if raw[:2] != b"\x1f\x8b":
        raise SpzError(f"{name} is not an SPZ file (no gzip stream)")
    import io
    import zlib

    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            head = f.read(16)
            if len(head) < 16:
                raise SpzError(f"{name} is cut short before the end of its SPZ header")
            magic, version, n, degree, bits, flags, _ = struct.unpack("<IIIBBBB", head)
            if magic != MAGIC:
                raise SpzError(f"{name} is a gzip file but not an SPZ splat")
            if version not in VERSIONS:
                raise SpzError(f"{name} is SPZ version {version}; Graft reads versions 1 to 3")
            if degree not in SH_REST:
                raise SpzError(f"{name} names SH degree {degree}; SPZ holds 0 to 3")
            if n > MAX_COUNT:
                raise SpzError(f"{name} holds {n:,} Gaussians; Graft reads up to {MAX_COUNT:,}")
            k = SH_REST[degree]
            pos_bytes = 6 if version == 1 else 9
            rot_bytes = 4 if version >= 3 else 3
            sizes = [n * pos_bytes, n, n * 3, n * 3, n * rot_bytes, n * k * 3]
            total = sum(sizes)
            if total > MAX_BYTES or total > max(SMALL_BYTES, len(raw) * MAX_RATIO):
                raise SpzError(f"{name} promises {n:,} Gaussians, {total >> 20:,} MB, more than Graft reads from a file of this size")
            body = f.read(total)
    except (OSError, EOFError, zlib.error) as e:
        raise SpzError(f"{name}: the SPZ stream is damaged ({e})") from None
    if len(body) < sum(sizes):
        raise SpzError(f"{name} is cut short: its header promises {n:,} Gaussians")
    parts, at = [], 0
    for size in sizes:
        parts.append(np.frombuffer(body, np.uint8, size, at))
        at += size
    pos, alpha, color, scale, rot, sh = parts
    if version == 1:
        means = pos.view("<f2").astype(np.float32).reshape(n, 3)
    else:
        b = pos.reshape(-1, 3).astype(np.int32)
        fixed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        fixed = np.where(fixed & 0x800000, fixed | ~0xFFFFFF, fixed)
        means = (fixed.astype(np.float32) / np.float32(1 << bits)).reshape(n, 3)
    a = np.clip(alpha.astype(np.float32) / 255.0, 0.25 / 255.0, 254.75 / 255.0)
    opacities = np.log(a / (1.0 - a))
    sh0 = (color.reshape(n, 3).astype(np.float32) / 255.0 - 0.5) / COLOR_SCALE
    scales = scale.reshape(n, 3).astype(np.float32) / 16.0 - 10.0
    if version >= 3:
        xyzw = _unpack_smallest_three(rot.reshape(n, 4))
    else:
        xyz = rot.reshape(n, 3).astype(np.float32) / 127.5 - 1.0
        w = np.sqrt(np.maximum(0.0, 1.0 - (xyz * xyz).sum(axis=1, keepdims=True)))
        xyzw = np.concatenate([xyz, w], axis=1)
    quats = np.concatenate([xyzw[:, 3:], xyzw[:, :3]], axis=1)
    quats /= np.maximum(np.linalg.norm(quats, axis=1, keepdims=True), 1e-12)
    shN = (sh.reshape(n, k, 3).astype(np.float32) - 128.0) / 128.0
    t = torch.from_numpy
    try:
        return Splat(t(means), t(scales), t(quats.astype(np.float32)), t(opacities.astype(np.float32)), t(sh0), t(shN), axes="opengl",
                     antialiased=bool(flags & FLAG_ANTIALIASED), name=Path(name).stem)
    except ValueError as e:
        raise SpzError(f"{name}: {e}") from None


def read_spz(path: Path, name: str | None = None) -> Splat:
    path = Path(path)
    return decode(path.read_bytes(), name or path.name)
