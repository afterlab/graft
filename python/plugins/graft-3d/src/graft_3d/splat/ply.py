"""3DGS splats in the standard binary PLY layout (the INRIA release's): one `vertex` element of float32 properties
`x y z nx ny nz f_dc_0..2 f_rest_0.. opacity scale_0..2 rot_0..3`, little endian. `f_rest` holds the higher spherical harmonic
bands channel by channel (all of red, then green, then blue). Graft writes that layout plus one comment line naming the axes, the
up vector and the antialiasing flag (`comment graft axes=opencv up=0,-1,0 antialiased=0`), which other readers skip. Read back,
a file Graft wrote gives the same numbers bit for bit; written again, the same bytes.

Files are untrusted: the header is bounded, the data length checked, and a PLY that is no 3DGS splat (a mesh or a point cloud), an
ASCII or big-endian one, or SuperSplat's compressed layout is refused with a sentence that says which.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from graft_3d.splat.value import AXES, SH_REST, Splat

MAGIC = b"ply\n"
MAX_HEADER = 64 * 1024
MAX_COUNT = 50_000_000
TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
         "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4", "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}
REQUIRED = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]


class PlyError(ValueError):
    """A file that is not a splat PLY Graft reads; the message is a sentence for the person."""


def _number(x: float) -> str:
    """A float32 the shortest way that reads back the same, without an exponent (Rust's `{}` of an f32 writes the same)."""
    return np.format_float_positional(np.float32(x), unique=True, trim="-")


def header_comment(splat: Splat) -> str:
    return f"comment graft axes={splat.axes} up={','.join(_number(u) for u in splat.up)} antialiased={int(splat.antialiased)}"


def property_names(rest: int) -> list[str]:
    return (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + [f"f_rest_{i}" for i in range(rest * 3)]
            + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])


def write_ply(splat: Splat, path: Path) -> Path:
    path = Path(path)
    n, k = splat.count, splat.shN.shape[1]
    names = property_names(k)
    head = ["ply", "format binary_little_endian 1.0", header_comment(splat), f"element vertex {n}"]
    head += [f"property float {p}" for p in names] + ["end_header"]
    rest = splat.shN.permute(0, 2, 1).reshape(n, 3 * k)
    columns = [splat.means, torch.zeros(n, 3), splat.sh0, rest, splat.opacities[:, None], splat.scales, splat.quats]
    data = torch.cat(columns, dim=1).contiguous().numpy().astype("<f4", copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        f.write(data.tobytes())
    return path


def _header(raw: bytes, name: str) -> tuple[list[str], int]:
    end = raw.find(b"end_header\n", 0, MAX_HEADER)
    if end < 0:
        raise PlyError(f"{name}: the PLY header does not end within {MAX_HEADER // 1024} KB")
    try:
        text = raw[:end].decode("ascii")
    except UnicodeDecodeError:
        raise PlyError(f"{name}: the PLY header is not plain text") from None
    return [line.strip() for line in text.replace("\r", "").split("\n")], end + len(b"end_header\n")


def parse_header(raw: bytes, name: str) -> tuple[dict, int]:
    """The header of a splat PLY: the vertex element's count and properties, the bytes before it, and the Graft comment."""
    if not raw.startswith(MAGIC):
        raise PlyError(f"{name} is not a PLY file")
    lines, data_start = _header(raw, name)
    fmt = next((line.split()[1:] for line in lines if line.startswith("format ")), None)
    if not fmt or fmt[0] != "binary_little_endian":
        kind = fmt[0] if fmt else "no"
        raise PlyError(f"{name}: a {kind} PLY; Graft reads 3DGS splats from binary little-endian PLY files only")
    elements: list[dict] = []
    comment: dict[str, str] = {}
    for line in lines[2:]:
        words = line.split()
        if not words:
            continue
        if words[0] == "comment" and words[1:2] == ["graft"]:
            comment.update(w.split("=", 1) for w in words[2:] if "=" in w)
        elif words[0] == "element" and len(words) == 3 and words[2].isdigit():
            elements.append({"name": words[1], "count": int(words[2]), "props": []})
        elif words[0] == "property" and elements:
            if words[1] == "list":
                elements[-1]["props"].append((words[-1], None))
            elif len(words) == 3 and words[1] in TYPES:
                elements[-1]["props"].append((words[2], TYPES[words[1]]))
            else:
                raise PlyError(f"{name}: the PLY property line {line!r} is not one Graft reads")
    names = {e["name"] for e in elements}
    if "chunk" in names or any(p[0].startswith("packed_") for e in elements for p in e["props"]):
        raise PlyError(f"{name} is a compressed PLY (SuperSplat's packed layout); save it from there as an uncompressed PLY or as SPZ")
    vertex = next((e for e in elements if e["name"] == "vertex"), None)
    have = {p[0] for p in vertex["props"]} if vertex else set()
    missing = [p for p in REQUIRED if p not in have]
    if vertex is None or missing:
        lacks = ", ".join(missing[:4]) + (" and more" if len(missing) > 4 else "")
        raise PlyError(f"{name} is a PLY but not a 3D Gaussian splat: it has no {lacks if vertex else 'vertex element'} "
                       "(a mesh or a point cloud?)")
    skip = 0
    for e in elements:
        if e is vertex:
            break
        if any(t is None for _, t in e["props"]):
            raise PlyError(f"{name}: the element {e['name']!r} before the Gaussians has list properties; Graft cannot skip it")
        skip += e["count"] * sum(np.dtype(t).itemsize for _, t in e["props"])
    if any(t is None for _, t in vertex["props"]):
        raise PlyError(f"{name}: the Gaussians have a list property, which a 3DGS PLY does not")
    if vertex["count"] > MAX_COUNT:
        raise PlyError(f"{name} holds {vertex['count']:,} Gaussians; Graft reads up to {MAX_COUNT:,}")
    rest = sorted(int(p[7:]) for p in have if p.startswith("f_rest_") and p[7:].isdigit())
    if rest != list(range(len(rest))) or len(rest) // 3 not in SH_REST.values() or len(rest) % 3:
        raise PlyError(f"{name} has {len(rest)} f_rest properties; a 3DGS splat has 0, 9, 24 or 45 (SH degree 0 to 3)")
    return {"count": vertex["count"], "props": vertex["props"], "rest": len(rest) // 3, "comment": comment}, data_start + skip


def read_ply(path: Path, name: str | None = None) -> Splat:
    path = Path(path)
    name = name or path.name
    with open(path, "rb") as f:
        head = f.read(MAX_HEADER)
    header, start = parse_header(head, name)
    dtype = np.dtype([(p, t) for p, t in header["props"]])
    n, size = header["count"], path.stat().st_size
    if start + n * dtype.itemsize > size:
        raise PlyError(f"{name} is cut short: its header promises {n:,} Gaussians, the file holds {max(0, size - start) // dtype.itemsize:,}")
    with open(path, "rb") as f:
        f.seek(start)
        rows = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)

    def col(*props: str) -> torch.Tensor:
        return torch.from_numpy(np.stack([rows[p].astype(np.float32) for p in props], axis=1).reshape(n, len(props)))

    k = header["rest"]
    rest = col(*[f"f_rest_{i}" for i in range(3 * k)]) if k else torch.zeros(n, 0)
    comment = header["comment"]
    axes = comment.get("axes", "opencv")
    if axes not in AXES:
        raise PlyError(f"{name}: its Graft comment names the axes {axes!r}; Graft knows {', '.join(AXES)}")
    try:
        up = [float(u) for u in comment["up"].split(",")] if "up" in comment else None
    except ValueError:
        raise PlyError(f"{name}: its Graft comment's up vector {comment['up']!r} is not three numbers") from None
    try:
        return Splat(col("x", "y", "z"), col("scale_0", "scale_1", "scale_2"), col("rot_0", "rot_1", "rot_2", "rot_3"), col("opacity")[:, 0],
                     col("f_dc_0", "f_dc_1", "f_dc_2"), rest.reshape(n, 3, k).permute(0, 2, 1), axes=axes, up=up,
                     antialiased=comment.get("antialiased") == "1", name=Path(name).stem)
    except ValueError as e:
        raise PlyError(f"{name}: {e}") from None
