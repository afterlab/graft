"""Wavefront OBJ writer for `Mesh`: `<stem>.obj`, a `<stem>.mtl` material and one PNG per texture beside them. A material names
one picture per property, so glTF's packed metallic-roughness texture becomes two grey ones.

Vertex colours are written as the common `v x y z r g b` extension; UVs flip to OBJ's bottom-left origin. The mesh is
written y-up. Returns every written path (the OBJ first).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graft_3d.mesh.glb import png_bytes
from graft_3d.mesh.mesh import Mesh

_MTL_MAPS = {"base_color": "map_Kd", "metallic": "map_Pm", "roughness": "map_Pr", "normal": "norm", "emissive": "map_Ke", "occlusion": "map_ao"}


def write_obj(mesh: Mesh, path: Path) -> list[Path]:
    mesh = mesh.y_up()
    path = Path(path)
    stem = path.stem
    written = [path]
    mtl_lines = [f"newmtl {stem}_material"]
    mat = mesh.material
    r, g_, b, a = (float(x) for x in mat["base_color_factor"])
    mtl_lines += [f"Kd {r:.6f} {g_:.6f} {b:.6f}", f"d {a:.6f}", f"Pm {float(mat['metallic_factor']):.6f}", f"Pr {float(mat['roughness_factor']):.6f}"]
    textures = dict(mesh.textures)
    if (packed := textures.pop("metallic_roughness", None)) is not None:
        textures["metallic"], textures["roughness"] = (packed[..., k : k + 1] for k in (2, 1))
    for slot, tex in textures.items():
        png = path.with_name(f"{stem}_{slot}.png")
        png.write_bytes(png_bytes(tex))
        written.append(png)
        mtl_lines.append(f"{_MTL_MAPS[slot]} {png.name}")
    mtl = path.with_suffix(".mtl")
    mtl.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")
    written.insert(1, mtl)

    v = mesh.vertices.numpy()
    lines = [f"# {mesh.num_vertices} vertices, {mesh.num_faces} faces", f"mtllib {mtl.name}", f"o {mesh.name}"]
    if mesh.colors is not None:
        c = mesh.colors.clamp(0, 1).numpy()
        lines += [f"v {x:.6f} {y:.6f} {z:.6f} {cr:.4f} {cg:.4f} {cb:.4f}" for (x, y, z), (cr, cg, cb, _a) in zip(v, c)]
    else:
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    if mesh.uvs is not None:
        lines += [f"vt {u:.6f} {1.0 - t:.6f}" for u, t in mesh.uvs.numpy()]
    if mesh.normals is not None:
        lines += [f"vn {x:.6f} {y:.6f} {z:.6f}" for x, y, z in mesh.normals.numpy()]
    lines.append(f"usemtl {stem}_material")
    f = mesh.faces.numpy().astype(np.int64) + 1
    if mesh.uvs is not None and mesh.normals is not None:
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f]
    elif mesh.uvs is not None:
        lines += [f"f {a}/{a} {b}/{b} {c}/{c}" for a, b, c in f]
    elif mesh.normals is not None:
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f]
    else:
        lines += [f"f {a} {b} {c}" for a, b, c in f]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return written
