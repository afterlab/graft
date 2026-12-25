"""glTF 2.0 binary (GLB) writer for `Mesh`: one mesh, one primitive, PNG textures embedded, a PBR metallic-roughness material.

The mesh is written y-up (glTF's convention). Accessors: POSITION (with min/max), NORMAL, TEXCOORD_0, COLOR_0 (float RGBA),
`_NAME` for each attribute of 1 to 4 components, and uint16/uint32 indices. A polygon mesh is marked with `FB_ngon_encoding`: triangles
in a row that start at one vertex are one polygon, which Blender and Graft's viewer read.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import torch

from graft_3d.mesh.mesh import Mesh

_FLOAT, _U16, _U32 = 5126, 5123, 5125
_VEC = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}


def png_bytes(tex: torch.Tensor) -> bytes:
    from PIL import Image

    arr = (tex.clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.shape[2] == 2:  # luminance + alpha has no PNG mode PIL writes from two channels directly
        arr = np.concatenate([arr[:, :, :1].repeat(3, axis=2), arr[:, :, 1:]], axis=2)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class _Bin:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def view(self, raw: bytes, target: int | None = None) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.data.extend(raw)
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, arr: np.ndarray, ctype: int, *, target: int, minmax: bool = False) -> int:
        count, comps = (arr.shape[0], 1) if arr.ndim == 1 else arr.shape
        acc = {"bufferView": self.view(np.ascontiguousarray(arr).tobytes(), target), "componentType": ctype, "count": int(count),
               "type": _VEC[comps]}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def unit_normals(mesh: Mesh) -> torch.Tensor:
    """The vertex normals at unit length, as glTF demands. Where they cancel out (a thin sheet with faces on both sides) the
    vertex takes the normal of one of its faces."""
    n = torch.nn.functional.normalize(mesh.normals.double(), dim=1)
    void = n.norm(dim=1) < 0.5
    if bool(void.any()):
        f = mesh.faces[void[mesh.faces].any(dim=1)]
        p = mesh.vertices[f].double()
        of_face = torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        of_face = torch.nn.functional.normalize(of_face, dim=1, eps=1e-300)
        f, of_face = f[of_face.norm(dim=1) > 0.5], of_face[of_face.norm(dim=1) > 0.5]
        up = torch.tensor([0.0, 1.0, 0.0], dtype=n.dtype).repeat(n.shape[0], 1)
        up[f.reshape(-1)] = of_face.repeat_interleave(3, dim=0)
        n = torch.where(void[:, None], up, n)
    return n.float()


def marks_polygons(mesh: Mesh) -> bool:
    """Whether every polygon starts at another vertex than the one before it, as the ngon encoding needs."""
    first, new = mesh.faces[:, 0], mesh.polygons.diff() != 0
    return bool((first[1:][new] != first[:-1][new]).all())


def to_glb(mesh: Mesh) -> bytes:
    mesh = mesh.y_up()
    if mesh.num_vertices == 0 or mesh.num_faces == 0:
        raise ValueError("an empty mesh cannot be written as GLB")
    b = _Bin()
    attrs = {"POSITION": b.accessor(mesh.vertices.numpy().astype(np.float32), _FLOAT, target=34962, minmax=True)}
    if mesh.normals is not None:
        attrs["NORMAL"] = b.accessor(unit_normals(mesh).numpy().astype(np.float32), _FLOAT, target=34962)
    if mesh.uvs is not None:
        attrs["TEXCOORD_0"] = b.accessor(mesh.uvs.numpy().astype(np.float32), _FLOAT, target=34962)
    if mesh.colors is not None:
        attrs["COLOR_0"] = b.accessor(mesh.colors.clamp(0, 1).numpy().astype(np.float32), _FLOAT, target=34962)
    for name, t in mesh.attributes.items():
        key = "_" + "".join(c if c.isalnum() else "_" for c in name.upper())
        attrs[key] = b.accessor(t.numpy().astype(np.float32), _FLOAT, target=34962)
    small = mesh.num_vertices < 65536
    idx = mesh.faces.reshape(-1).numpy().astype(np.uint16 if small else np.uint32)
    indices = b.accessor(idx, _U16 if small else _U32, target=34963)

    mat = mesh.material
    pbr = {"baseColorFactor": [float(x) for x in mat["base_color_factor"]], "metallicFactor": float(mat["metallic_factor"]),
           "roughnessFactor": float(mat["roughness_factor"])}
    material = {"name": f"{mesh.name}_material", "pbrMetallicRoughness": pbr, "doubleSided": bool(mat.get("double_sided", True)),
                "alphaMode": str(mat.get("alpha_mode", "OPAQUE"))}
    if any(mat.get("emissive_factor", [0, 0, 0])):
        material["emissiveFactor"] = [float(x) for x in mat["emissive_factor"]]
    images, textures = [], []

    def texture(slot: str) -> dict | None:
        if slot not in mesh.textures:
            return None
        images.append({"bufferView": b.view(png_bytes(mesh.textures[slot])), "mimeType": "image/png", "name": slot})
        textures.append({"sampler": 0, "source": len(images) - 1})
        return {"index": len(textures) - 1}

    if (t := texture("base_color")) is not None:
        pbr["baseColorTexture"] = t
    if (t := texture("metallic_roughness")) is not None:
        pbr["metallicRoughnessTexture"] = t
    for slot, key in (("normal", "normalTexture"), ("occlusion", "occlusionTexture"), ("emissive", "emissiveTexture")):
        if (t := texture(slot)) is not None:
            material[key] = t
            if slot == "emissive" and "emissiveFactor" not in material:
                material["emissiveFactor"] = [1.0, 1.0, 1.0]

    doc: dict = {
        "asset": {"version": "2.0", "generator": "Graft"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh.name}],
        "meshes": [{"name": mesh.name, "primitives": [{"attributes": attrs, "indices": indices, "material": 0, "mode": 4}]}],
        "materials": [material],
        "accessors": b.accessors,
        "bufferViews": b.views,
        "buffers": [{"byteLength": 0}],
    }
    if mesh.polygons is not None and marks_polygons(mesh):
        doc["meshes"][0]["primitives"][0]["extensions"] = {"FB_ngon_encoding": {}}
        doc["extensionsUsed"] = ["FB_ngon_encoding"]
    if images:
        doc.update(images=images, textures=textures, samplers=[{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}])
    while len(b.data) % 4:
        b.data.append(0)
    doc["buffers"][0]["byteLength"] = len(b.data)
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(b.data)
    return b"".join([struct.pack("<III", 0x46546C67, 2, total), struct.pack("<II", len(js), 0x4E4F534A), js,
                     struct.pack("<II", len(b.data), 0x004E4942), bytes(b.data)])


def write_glb(mesh: Mesh, path: Path) -> Path:
    Path(path).write_bytes(to_glb(mesh))
    return Path(path)
