"""Round-trip check of the bake module: unwrap a mesh, render a checker texture from six views, bake the views back.

    python -m graft_3d.bake.selfcheck MESH.obj --size 1024 --device cpu --out DIR

Writes the six renders, the source and baked textures and summary.json (timings, chart count, coverage and the
texel error of the round trip) to DIR. Without a mesh a UV sphere is used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import back_project, fill_holes, orbit_cameras, pad_seams, render_views, uv_maps, uv_unwrap


def read_obj(path: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and triangles of an OBJ file (polygons are fanned; UVs and normals are ignored)."""
    verts, faces = [], []
    for line in Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(x) for x in p[1:4]])
        elif p[0] == "f":
            ids = [int(x.split("/")[0]) for x in p[1:]]
            ids = [i - 1 if i > 0 else len(verts) + i for i in ids]
            faces.extend([ids[0], ids[k], ids[k + 1]] for k in range(1, len(ids) - 1))
    return torch.tensor(verts, dtype=torch.float32), torch.tensor(faces, dtype=torch.long)


def uv_sphere(rings: int = 32, segments: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    verts = [[0.0, 1.0, 0.0]]
    for r in range(1, rings):
        t = math.pi * r / rings
        for s in range(segments):
            a = 2 * math.pi * s / segments
            verts.append([math.sin(t) * math.cos(a), math.cos(t), math.sin(t) * math.sin(a)])
    verts.append([0.0, -1.0, 0.0])
    faces = []
    for s in range(segments):
        faces.append([0, 1 + (s + 1) % segments, 1 + s])
    for r in range(rings - 2):
        for s in range(segments):
            a, b = 1 + r * segments + s, 1 + r * segments + (s + 1) % segments
            faces += [[a, b, b + segments], [a, b + segments, a + segments]]
    last = len(verts) - 1
    base = 1 + (rings - 2) * segments
    for s in range(segments):
        faces.append([last, base + s, base + (s + 1) % segments])
    return torch.tensor(verts), torch.tensor(faces)


def checker(size: int, squares: int = 16, device="cpu") -> torch.Tensor:
    ij = torch.arange(size, device=device) * squares // size
    board = ((ij[:, None] + ij[None, :]) % 2).float()
    hue = torch.linspace(0.0, 1.0, size, device=device)
    return torch.stack([0.15 + 0.7 * board, 0.15 + 0.7 * hue[:, None].expand(size, size), 0.85 - 0.7 * board], dim=-1)


def _png(path: Path, img: torch.Tensor) -> None:
    from PIL import Image

    arr = (img.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
    Image.fromarray(arr if arr.shape[-1] != 1 else arr[..., 0]).save(path)


def run(mesh: str | None, size: int, device: str, out: Path, views: int = 6) -> dict:
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    times: dict[str, float] = {}

    def tick(name, t0):
        sync()
        times[name] = round(time.perf_counter() - t0, 4)

    vertices, faces = read_obj(mesh) if mesh else uv_sphere()
    lo, hi = vertices.min(0).values, vertices.max(0).values
    vertices = (vertices - (lo + hi) / 2) / float((hi - lo).max()) * 1.6  # fit in [-0.8, 0.8]^3

    t0 = time.perf_counter()
    unwrap = uv_unwrap(vertices, faces, resolution=size, padding=max(2, size // 256))
    tick("unwrap", t0)

    vertices, faces = vertices.to(device), faces.to(device)
    uvs, uv_faces = unwrap.uvs.to(device), unwrap.uv_faces.to(device)
    texture = checker(size, device=device)
    cams = orbit_cameras(radius=2.5, ortho_half_height=1.0)[:views]

    t0 = time.perf_counter()
    maps = uv_maps(vertices, faces, uvs, uv_faces, size)
    tick("uv_maps", t0)
    t0 = time.perf_counter()
    rendered = render_views(vertices, faces, cams, size, uvs=uvs, uv_faces=uv_faces, texture=texture)
    tick("render_views", t0)
    t0 = time.perf_counter()
    baked, weight = back_project(rendered.color, cams, vertices, faces, maps, alpha=rendered.mask.float())
    tick("back_project", t0)
    t0 = time.perf_counter()
    seen = weight > 0
    filled = fill_holes(baked, seen)
    padded, grown = pad_seams(filled * maps.mask.unsqueeze(-1), maps.mask, pixels=max(2, size // 256))
    tick("fill_and_pad", t0)

    err = (baked - texture).abs()[seen]
    mae = float(err.mean()) if err.numel() else float("nan")
    mse = float((err**2).mean()) if err.numel() else float("nan")
    # Texels that change after re-rendering the baked texture: the round trip through the views.
    again = render_views(vertices, faces, cams, size, uvs=uvs, uv_faces=uv_faces, texture=padded)
    view_err = float((again.color - rendered.color).abs()[rendered.mask].mean())

    out.mkdir(parents=True, exist_ok=True)
    for k in range(views):
        _png(out / f"view{k}.png", rendered.color[k])
        _png(out / f"view{k}-baked.png", again.color[k])
        _png(out / f"normal{k}.png", rendered.normal[k] * 0.5 + 0.5)
    _png(out / "texture-source.png", texture.flip(0))
    _png(out / "texture-baked.png", padded.flip(0))
    _png(out / "texture-coverage.png", torch.stack([maps.mask, seen, grown], -1).float().flip(0))
    summary = {
        "mesh": Path(mesh).name if mesh else "uv_sphere",
        "device": device,
        "vertices": int(vertices.shape[0]),
        "faces": int(faces.shape[0]),
        "uv_vertices": int(uvs.shape[0]),
        "charts": unwrap.charts,
        "atlas_utilization": round(unwrap.utilization, 4),
        "texture_size": size,
        "views": views,
        "texels_in_charts": int(maps.mask.sum()),
        "texels_seen": int(seen.sum()),
        "coverage": round(float(seen.sum()) / max(1, int(maps.mask.sum())), 4),
        "texel_mae": round(mae, 5),
        "texel_psnr_db": round(10 * math.log10(1.0 / mse), 2) if mse > 0 else None,
        "rerender_mae": round(view_err, 5),
        "seconds": times,
    }
    if device.startswith("cuda"):
        summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mesh", nargs="?")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("bake-selfcheck"))
    a = ap.parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    print(json.dumps(run(a.mesh, a.size, a.device, a.out, a.views), indent=2))


if __name__ == "__main__":
    main()
