"""SaveMesh, RenderMesh, VoxelsToMesh and CleanMesh: the nodes every 3D family's output goes through."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_3d.bake import vertex_normals
from graft_3d.mesh import clean
from graft_3d.mesh.glb import write_glb
from graft_3d.mesh.mesh import KIND, Mesh
from graft_3d.mesh.obj import write_obj
from graft_3d.mesh.render import render, turntable
from graft_3d.mesh.simplify import simplify
from graft_3d.mesh.voxels import KIND as VOXELS_KIND
from graft_3d.mesh.voxels import voxel_mesh
from graft_core.image.save import SAVE_FOLDER, next_path, safe_prefix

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
        SAVE_FOLDER,
        In("format", "String", default="glb", choices=list(FORMATS)),
        In("poster", "Bool", default=True, description="Also write `<file>.png`, a 512 px preview from the front-right."),
    ],
    outputs=[Out("file", "File<model/*>")],
    device="cpu",
    cache="none",
    output_node=True,
)
def save_mesh(ctx: g.Context, *, mesh: Mesh, filename_prefix, folder="", format, poster) -> dict:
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


@g.node(
    id="CleanMesh",
    version="1.0",
    title="Clean up mesh",
    category="3d/mesh",
    keywords=["simplify mesh", "decimate", "reduce polygons", "fill holes", "remove floaters", "fix normals", "repair mesh"],
    description="Repair and lighten a generated mesh: drop degenerate and duplicate faces, take sheets that share an edge with more "
                "than two faces apart, wind every face the "
                "same way and outwards, close small holes, remove small floating parts, and simplify to a face budget (quadric "
                "error edge collapses). Vertex colours and attributes follow the surface; normals are recomputed. Clean a mesh "
                "before it is UV-mapped and textured: one with UVs or textures is refused.",
    inputs=[
        In("mesh", MESH),
        In("target_faces", "Int", default=200000, min=0, max=10000000, step=1000, label="Target faces",
           description="Simplify to at most this many triangles; 0 = no simplification."),
        In("fill_holes", "Float", default=0.02, min=0.0, max=1.0, step=0.005, label="Fill holes up to",
           description="Largest hole perimeter that is closed, as a share of the bounding-box diagonal; 0 = off."),
        In("min_part_area", "Float", default=0.00001, min=0.0, max=0.5, step=0.00001, advanced=True, label="Smallest part",
           description="Floating parts with a smaller area are removed, as a share of the squared bounding-box diagonal; 0 = keep all."),
        In("fix_winding", "Bool", default=True, advanced=True,
           description="Wind every face consistently and outwards (hole filling needs it)."),
    ],
    outputs=[Out("mesh", MESH), Out("vertices", "Int"), Out("faces", "Int")],
    device="any",
    cache="memory",
)
def clean_mesh(ctx: g.Context, *, mesh: Mesh, target_faces, fill_holes, min_part_area, fix_winding) -> dict:
    if mesh.num_faces == 0:
        raise g.UserError("the mesh has no faces")
    if mesh.uvs is not None or mesh.textures:
        raise g.UserError("the mesh has UVs or textures, which clean-up would break; clean it before it is UV-mapped and textured")
    device = _device(ctx)
    v, f = mesh.vertices.to(device), mesh.faces.to(device)
    lo, hi = mesh.bounds()
    diag = float((hi - lo).norm()) or 1.0
    names = [("colors", mesh.colors)] + [(k, t) for k, t in mesh.attributes.items()]
    widths = [t.shape[1] for _, t in names if t is not None]
    attrs = torch.cat([t for _, t in names if t is not None], dim=1).to(device) if widths else None
    before = mesh.num_faces
    with torch.no_grad():
        v, f, attrs = clean.clean(v, f, attrs)
        if fix_winding:
            f = clean.unify_orientation(v, f, check=ctx.check_cancelled)
            v, f, attrs = clean.fill_holes(v, f, float(fill_holes) * diag, attrs)
        f = clean.remove_small_parts(v, f, float(min_part_area) * diag * diag)
        if int(target_faces) > 0 and f.shape[0] > int(target_faces):
            def check(n: int, r: int) -> None:
                ctx.progress(max(0, before - n), max(1, before - int(target_faces)), "simplify")
                ctx.check_cancelled()
            v, f, attrs = simplify(v, f, int(target_faces), attrs=attrs, check=check)
            v, f, attrs = clean.clean(v, f, attrs)
            if fix_winding:
                f = clean.unify_orientation(v, f)
        out = clean.compact(v, f, *([attrs] if attrs is not None else []))
    v, f = out[0], out[1]
    if f.shape[0] == 0:
        raise g.UserError("nothing is left of the mesh after clean-up; lower min_part_area")
    split, kept = {}, out[2] if attrs is not None else None
    at = 0
    for name, t in names:
        if t is not None:
            split[name] = kept[:, at : at + t.shape[1]].cpu()
            at += t.shape[1]
    colors = split.pop("colors", None)
    result = Mesh(v.cpu(), f.cpu(), normals=vertex_normals(v, f).cpu(), colors=None if colors is None else colors.clamp(0, 1), material=mesh.material,
                  attributes=split, up=mesh.up, name=mesh.name)
    ctx.log.info("clean-up: %d -> %d faces, %d vertices, %d open edges", before, result.num_faces, result.num_vertices,
                 clean.boundary_edge_count(result.faces, result.num_vertices))
    return {"mesh": result, "vertices": result.num_vertices, "faces": result.num_faces}
