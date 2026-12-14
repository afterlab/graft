"""SaveMesh, RenderMesh and VoxelsToMesh: the nodes every 3D family's output goes through."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.mesh.glb import write_glb
from graft_3d.mesh.mesh import KIND, Mesh
from graft_3d.mesh.obj import write_obj
from graft_3d.mesh.render import render, turntable
from graft_3d.mesh.voxels import KIND as VOXELS_KIND
from graft_3d.mesh.voxels import voxel_mesh
from graft_core.image.save import next_path, safe_prefix

MESH = f"Opaque<{KIND}>"
VOXELS = f"Opaque<{VOXELS_KIND}>"
FORMATS = {"glb": ("glb", "model/gltf-binary"), "obj": ("obj", "model/obj")}


def _hex(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    if len(c) not in (6, 8):
        raise g.UserError(f"background must be #RRGGBB, got {color!r}")
    return tuple(int(c[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


@g.node(
    id="SaveMesh",
    version="1.0",
    title="Save mesh",
    category="3d/mesh",
    keywords=["export mesh", "glb", "gltf", "obj", "3d model", "save 3d"],
    description="Write a mesh to `<prefix>_NNNNN.glb` (glTF binary with embedded PNG textures and a PBR material) or `.obj` "
                "(with a .mtl and one PNG per texture) in the output folder. With `poster`, a PNG preview of the mesh is written "
                "beside it. A z-up mesh (TRELLIS) is turned to y-up, as glTF expects.",
    inputs=[
        In("mesh", MESH),
        In("filename_prefix", "String", default="graft", description="May name sub-folders (a/b/name); only plain names are used."),
        In("format", "String", default="glb", choices=list(FORMATS)),
        In("poster", "Bool", default=True, description="Also write `<file>.png`, a 512 px preview from the front-right."),
    ],
    outputs=[Out("file", "File<model/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_mesh(ctx: g.Context, *, mesh: Mesh, filename_prefix, format, poster) -> dict:
    if format not in FORMATS:
        raise g.UserError(f"format must be one of {list(FORMATS)}, got {format!r}")
    if mesh.num_faces == 0:
        raise g.UserError("the mesh has no faces; there is nothing to save")
    sink = ctx.sink()
    if sink is None:
        raise g.UserError("SaveMesh is an output node; the host gave it no output folder")
    ext, mime = FORMATS[format]
    sub, stem = safe_prefix(filename_prefix, sink.get("filename_prefix") or "graft")
    out = Path(sink["output_dir"])
    path = next_path(out / sub if sub else out, stem, ext)
    try:
        written = [write_glb(mesh, path)] if format == "glb" else write_obj(mesh, path)
        if poster:
            from PIL import Image

            img, _ = render(mesh, width=512, height=512)
            png = path.with_name(path.name + ".png")
            Image.fromarray((img.numpy() * 255 + 0.5).astype("uint8")).save(png)
            written.append(png)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    ctx.log.info("%s: %s (%s)", path.name, mesh.summary(), ", ".join(p.name for p in written[1:]) or "no side files")
    return {"file": ctx.emit_file(path, mime, meta={"mime": mime, "vertices": mesh.num_vertices, "faces": mesh.num_faces,
                                                     "files": [p.name for p in written]})}


@g.node(
    id="RenderMesh",
    version="1.0",
    title="Render mesh preview",
    category="3d/mesh",
    keywords=["mesh preview", "turntable", "poster", "render 3d", "orbit"],
    description="Render a quick preview of a mesh: one poster (`frames` 1) or a turntable of `frames` views around the up axis, "
                "as an image batch plus the coverage mask. Two-sided Lambert shading over the base colour texture, vertex colours "
                "or material colour; a preview, not a physically based render.",
    inputs=[
        In("mesh", MESH),
        In("frames", "Int", default=1, min=1, max=120, description="1 = a single poster; more = evenly spaced turntable views."),
        In("width", "Int", default=512, min=64, max=2048, step=8),
        In("height", "Int", default=512, min=64, max=2048, step=8),
        In("yaw", "Float", default=30.0, min=-360.0, max=360.0, step=1.0, description="Start angle around the up axis, degrees."),
        In("pitch", "Float", default=20.0, min=-89.0, max=89.0, step=1.0, description="Camera elevation, degrees."),
        In("fov", "Float", default=35.0, min=5.0, max=120.0, step=1.0, label="FOV", advanced=True),
        In("background", "String", default="#212124", widget=g.w.color()),
    ],
    outputs=[Out("image", "Image"), Out("mask", "Mask")],
    device="any",
    cache="memory",
)
def render_mesh(ctx: g.Context, *, mesh: Mesh, frames, width, height, yaw, pitch, fov, background) -> dict:
    if mesh.num_faces == 0:
        raise g.UserError("the mesh has no faces; there is nothing to render")
    def check(i: int) -> None:
        ctx.progress(i + 1, frames, "render")
        ctx.check_cancelled()
    img, mask = turntable(mesh, frames=int(frames), width=int(width), height=int(height), pitch=float(pitch), fov=float(fov),
                          start=float(yaw), background=_hex(background), device=_device(ctx), check=check)
    return {"image": g.ImageValue(img), "mask": g.MaskValue(mask)}


@g.node(
    id="VoxelsToMesh",
    version="1.0",
    title="Voxels to mesh",
    category="3d/mesh",
    keywords=["voxel mesh", "blocky mesh", "occupancy", "sparse structure"],
    description="The blocky surface of a voxel set: one quad per exposed cell face, flat normals, cell colours when the voxels "
                "carry them. Useful to look at a sparse structure before decoding a full mesh.",
    inputs=[In("voxels", VOXELS)],
    outputs=[Out("mesh", MESH), Out("faces", "Int")],
    device="cpu",
    cache="memory",
)
def voxels_to_mesh(ctx: g.Context, *, voxels) -> dict:
    mesh = voxel_mesh(voxels)
    ctx.log.info("%d voxels at %d^3 -> %s", len(voxels), voxels.resolution, mesh.summary())
    return {"mesh": mesh, "faces": mesh.num_faces}
