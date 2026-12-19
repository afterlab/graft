"""ApplyLUT: .cube colour lookup tables (3-D and 1-D), trilinear lookup through grid_sample, strength blend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import graft as g
import numpy as np
import torch
import torch.nn.functional as F
from graft import In, Out

from graft_core.image.tensors import compute_device, rgb_of

MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_3D, MAX_1D = 129, 1 << 16


@dataclass(frozen=True)
class Lut:
    """`table` is `[N, 3]` for a 1-D LUT and `[N, N, N, 3]` indexed `[blue, green, red]` for a 3-D one."""

    dims: int
    size: int
    table: torch.Tensor
    domain_min: tuple[float, float, float]
    domain_max: tuple[float, float, float]
    title: str = ""


def _triple(words: list[str], keyword: str) -> tuple[float, float, float]:
    if len(words) != 3:
        raise g.UserError(f"{keyword} needs three numbers")
    return float(words[0]), float(words[1]), float(words[2])


def parse_cube(text: str) -> Lut:
    """Parse the Adobe/Resolve .cube format (comments, TITLE, DOMAIN_MIN/MAX, LUT_1D_SIZE, LUT_3D_SIZE)."""
    size1 = size3 = 0
    dmin, dmax, title = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ""
    data: list[str] = []
    try:
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            head, *rest = line.split()
            key = head.upper()
            if key == "TITLE":
                title = line[len(head):].strip().strip('"')
            elif key == "DOMAIN_MIN":
                dmin = _triple(rest, key)
            elif key == "DOMAIN_MAX":
                dmax = _triple(rest, key)
            elif key == "LUT_1D_SIZE":
                size1 = int(rest[0])
            elif key == "LUT_3D_SIZE":
                size3 = int(rest[0])
            elif key in ("LUT_1D_INPUT_RANGE", "LUT_3D_INPUT_RANGE"):
                dmin, dmax = (float(rest[0]),) * 3, (float(rest[1]),) * 3
            elif key[0].isalpha():
                continue  # an unknown keyword (LUT_IN_VIDEO_RANGE and friends)
            else:
                if len(rest) != 2:
                    raise g.UserError(f"a LUT row needs three numbers, got {line!r}")
                data.append(line)
    except (ValueError, IndexError) as exc:
        raise g.UserError(f"the .cube file is malformed: {exc}") from exc
    if bool(size1) == bool(size3):
        raise g.UserError("the .cube file must declare exactly one of LUT_1D_SIZE and LUT_3D_SIZE")
    dims, size = (1, size1) if size1 else (3, size3)
    if size < 2 or size > (MAX_1D if dims == 1 else MAX_3D):
        raise g.UserError(f"a {dims}-D LUT of size {size} is outside the supported range 2..{MAX_1D if dims == 1 else MAX_3D}")
    want = size if dims == 1 else size**3
    if len(data) != want:
        raise g.UserError(f"the LUT declares {want} rows and holds {len(data)}")
    values = np.array(" ".join(data).split(), dtype=np.float32).reshape(want, 3)
    if not np.isfinite(values).all():
        raise g.UserError("the LUT holds values that are not finite numbers")
    table = torch.from_numpy(values)
    if dims == 3:
        table = table.reshape(size, size, size, 3)  # the red index runs fastest: [blue][green][red]
    if any(hi <= lo for lo, hi in zip(dmin, dmax)):
        raise g.UserError("DOMAIN_MAX must be greater than DOMAIN_MIN in every channel")
    return Lut(dims, size, table, dmin, dmax, title)


_CACHE: dict[tuple[str, int, int], Lut] = {}


def load_cube(path: Path) -> Lut:
    stat = path.stat()
    if stat.st_size > MAX_FILE_BYTES:
        raise g.UserError(f"{path.name} is larger than {MAX_FILE_BYTES >> 20} MiB")
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _CACHE:
        if len(_CACHE) >= 8:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = parse_cube(path.read_text(encoding="utf-8", errors="replace"))
    return _CACHE[key]


def lookup(lut: Lut, image: torch.Tensor) -> torch.Tensor:
    """Map `[B, H, W, 3]` (0..1) through the LUT; input outside the LUT's domain clamps to its edge."""
    lo = torch.tensor(lut.domain_min, device=image.device)
    hi = torch.tensor(lut.domain_max, device=image.device)
    pos = ((image - lo) / (hi - lo)).clamp(0.0, 1.0)
    table = lut.table.to(image.device)
    if lut.dims == 3:
        volume = table.permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, blue, green, red]
        grid = (pos * 2.0 - 1.0).unsqueeze(0)  # (x, y, z) = (red, green, blue)
        out = F.grid_sample(volume, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return out[0].permute(1, 2, 3, 0)
    scaled = pos * (lut.size - 1)
    i0 = scaled.floor().clamp(max=lut.size - 2).long()
    frac = scaled - i0
    chans = []
    for c in range(3):
        col = table[:, c]
        chans.append(col[i0[..., c]] * (1.0 - frac[..., c]) + col[i0[..., c] + 1] * frac[..., c])
    return torch.stack(chans, dim=-1)


def apply_lut(lut: Lut, image: torch.Tensor, strength: float) -> torch.Tensor:
    out = torch.cat([lookup(lut, frame.unsqueeze(0)) for frame in image])
    return (image + (out - image) * strength).clamp(0.0, 1.0)


@g.node(
    id="ApplyLUT",
    version="1.0",
    title="Apply LUT",
    category="image/adjust",
    keywords=["lut", "cube lut", "color lookup", "3dlut", "color grading"],
    description="Apply a .cube colour lookup table (3-D with trilinear interpolation, or 1-D) and blend it in by strength.",
    inputs=[
        In("image", "Image"),
        In("lut", "ModelFile<lut>", label="LUT", widget=g.w.model("lut")),
        In("strength", "Float", default=1.0, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Share of the result, 0 to 1 (0 = the original)."),
    ],
    outputs=[Out("image", "Image")],
    device="any",
)
def apply_lut_node(ctx: g.Context, *, image, lut, strength) -> dict:
    cube = load_cube(Path(ctx.resolve_model(lut)))
    out = apply_lut(cube, rgb_of(image).to(compute_device(ctx)), float(strength))
    return {"image": g.ImageValue(out.cpu())}
