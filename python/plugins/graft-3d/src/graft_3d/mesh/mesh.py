"""`Opaque<graft.mesh3d.mesh>`: one triangle mesh with optional normals, UVs, vertex colours, PBR textures and attributes.

Geometry is float32 `vertices [V, 3]` and `faces [F, 3]` (vertex indices). Optional per-vertex `normals [V, 3]`,
`uvs [V, 2]` (glTF convention: origin top left) and `colors [V, 4]` (linear 0..1, RGBA). `textures` maps a PBR slot to an
`[H, W, C]` float32 0..1 image: `base_color` (RGB or RGBA), `metallic_roughness` (glTF packing: G roughness, B metallic),
`normal`, `occlusion`, `emissive`. `material` holds the scalar factors. `attributes` maps a name to a per-vertex
`[V, k]` tensor (written to GLB as `_NAME` attributes). `up` names the axis that points up in the mesh's own frame
(`y`, as glTF, or `z`, as TRELLIS); writers and the renderer turn a `z`-up mesh to `y`-up.

A mesh of quads or other polygons (from `graft.std` Remesh) has `polygons [F]`: the polygon each triangle is of, counted from
0. A polygon's triangles follow each other and fan out from its first corner, so the writers can put it together again.

It crosses processes as named tensors plus JSON (no pickle).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_3d.mesh.clean import add_at

KIND = "graft.mesh3d.mesh"


def digest(tensors: dict[str, torch.Tensor], meta: dict[str, Any] | None = None) -> str:
    """A short content hash of a bundle (names, dtypes, shapes, bytes and metadata): stable reprs for opaque values."""
    import hashlib
    import json

    h = hashlib.sha256(json.dumps(meta or {}, sort_keys=True, default=str).encode())
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()[:12]
SLOTS = ("base_color", "metallic_roughness", "normal", "occlusion", "emissive")
DEFAULT_MATERIAL = {"base_color_factor": [1.0, 1.0, 1.0, 1.0], "metallic_factor": 0.0, "roughness_factor": 1.0, "emissive_factor": [0.0, 0.0, 0.0],
                    "alpha_mode": "OPAQUE", "double_sided": True}


def _float(t: torch.Tensor | None, cols: tuple[int, ...], what: str, rows: int | None) -> torch.Tensor | None:
    if t is None:
        return None
    t = torch.as_tensor(t).detach().to("cpu", torch.float32)
    if t.ndim != 2 or t.shape[1] not in cols or (rows is not None and t.shape[0] != rows):
        raise ValueError(f"mesh: {what} must be [{rows if rows is not None else 'N'}, {'|'.join(map(str, cols))}], got {tuple(t.shape)}")
    return t.contiguous()


@g.opaque(KIND)
class Mesh:
    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor, *, normals: torch.Tensor | None = None, uvs: torch.Tensor | None = None,
                 colors: torch.Tensor | None = None, textures: dict[str, torch.Tensor] | None = None, material: dict[str, Any] | None = None,
                 attributes: dict[str, torch.Tensor] | None = None, polygons: torch.Tensor | None = None, up: str = "y", name: str = "mesh"):
        self.vertices = _float(vertices, (3,), "vertices", None)
        n = self.vertices.shape[0]
        faces = torch.as_tensor(faces).detach().to("cpu", torch.int64)
        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError(f"mesh: faces must be [F, 3], got {tuple(faces.shape)}")
        if faces.numel() and (int(faces.min()) < 0 or int(faces.max()) >= n):
            raise ValueError(f"mesh: a face names a vertex outside 0..{n - 1}")
        self.faces = faces.contiguous()
        self.polygons: torch.Tensor | None = None
        if polygons is not None:
            self.polygons = torch.as_tensor(polygons).detach().to("cpu", torch.int64).contiguous()
            if self.polygons.shape != (len(faces),):
                raise ValueError(f"mesh: polygons must be [{len(faces)}], got {tuple(self.polygons.shape)}")
            step, before = self.polygons.diff(), faces[:-1]
            fans = (faces[1:, 0] == before[:, 0]) & (faces[1:, 1] == before[:, 2])
            if len(faces) and (int(self.polygons[0]) != 0 or not bool(((step == 1) | ((step == 0) & fans)).all())):
                raise ValueError("mesh: polygons must count from 0, each a fan of triangles from its first corner")
        self.normals = _float(normals, (3,), "normals", n)
        self.uvs = _float(uvs, (2,), "uvs", n)
        if colors is not None and torch.as_tensor(colors).shape[-1] == 3:
            colors = torch.cat([torch.as_tensor(colors).float(), torch.ones(n, 1)], dim=1)
        self.colors = _float(colors, (4,), "colors", n)
        self.textures: dict[str, torch.Tensor] = {}
        for slot, tex in (textures or {}).items():
            if slot not in SLOTS:
                raise ValueError(f"mesh: unknown texture slot {slot!r}; slots are {list(SLOTS)}")
            tex = torch.as_tensor(tex).detach().to("cpu", torch.float32)
            if tex.ndim != 3 or tex.shape[2] not in (1, 2, 3, 4):
                raise ValueError(f"mesh: texture {slot} must be [H, W, C], got {tuple(tex.shape)}")
            self.textures[slot] = tex.clamp(0, 1).contiguous()
        if self.textures and self.uvs is None:
            raise ValueError("mesh: textures need per-vertex uvs")
        self.material = {**DEFAULT_MATERIAL, **(material or {})}
        self.attributes = {str(k): _float(v if torch.as_tensor(v).ndim == 2 else torch.as_tensor(v)[:, None], (1, 2, 3, 4), f"attribute {k}", n)
                           for k, v in (attributes or {}).items()}
        if up not in ("y", "z"):
            raise ValueError(f"mesh: up must be 'y' or 'z', got {up!r}")
        self.up, self.name = up, str(name)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def polygon_faces(self) -> list[list[int]]:
        """The corners of every face: polygons put together again, else the triangles."""
        if self.polygons is None:
            return self.faces.tolist()
        out: list[list[int]] = []
        for (a, b, c), p in zip(self.faces.tolist(), self.polygons.tolist()):
            if p == len(out):
                out.append([a, b, c])
            else:
                out[p].append(c)
        return out

    def y_up(self) -> "Mesh":
        """The same mesh in a y-up frame (a z-up mesh is turned -90 degrees about x: (x, y, z) -> (x, z, -y))."""
        if self.up == "y":
            return self
        def turn(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else torch.stack([t[:, 0], t[:, 2], -t[:, 1]], dim=1)
        return Mesh(turn(self.vertices), self.faces, normals=turn(self.normals), uvs=self.uvs, colors=self.colors, textures=self.textures,
                    material=self.material, attributes=self.attributes, polygons=self.polygons, up="y", name=self.name)

    def face_normals(self) -> torch.Tensor:
        v = self.vertices[self.faces]
        n = torch.linalg.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        return torch.nn.functional.normalize(n, dim=1)

    def vertex_normals(self) -> torch.Tensor:
        """The stored normals, else area-weighted face normals summed per vertex."""
        if self.normals is not None:
            return self.normals
        v = self.vertices[self.faces]
        fn = torch.linalg.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        out = torch.zeros_like(self.vertices)
        for i in range(3):
            add_at(out, self.faces[:, i], fn)
        return torch.nn.functional.normalize(out, dim=1)

    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.num_vertices == 0:
            return torch.zeros(3), torch.zeros(3)
        return self.vertices.amin(0), self.vertices.amax(0)

    def summary(self) -> str:
        parts = [f"{self.num_vertices} vertices, {self.num_faces} faces"]
        if self.polygons is not None:
            parts = [f"{self.num_vertices} vertices, {len(self.polygons.unique())} faces ({self.num_faces} triangles)"]
        parts += [p for p, t in (("normals", self.normals), ("uvs", self.uvs), ("vertex colours", self.colors)) if t is not None]
        parts += [f"{k} {t.shape[1]}x{t.shape[0]}" for k, t in self.textures.items()]
        return ", ".join(parts)

    def __repr__(self) -> str:
        return f"Mesh({self.summary()}, up {self.up}, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        tensors: dict[str, torch.Tensor] = {"vertices": self.vertices, "faces": self.faces.to(torch.int32)}
        for k in ("normals", "uvs", "colors"):
            if getattr(self, k) is not None:
                tensors[k] = getattr(self, k)
        if self.polygons is not None:
            tensors["polygons"] = self.polygons.to(torch.int32)
        tensors.update({f"texture.{k}": v for k, v in self.textures.items()})
        tensors.update({f"attr.{k}": v for k, v in self.attributes.items()})
        return tensors, {"material": self.material, "up": self.up, "name": self.name}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Mesh":
        return cls(tensors["vertices"], tensors["faces"], normals=tensors.get("normals"), uvs=tensors.get("uvs"), colors=tensors.get("colors"),
                   textures={k[8:]: v for k, v in tensors.items() if k.startswith("texture.")},
                   attributes={k[5:]: v for k, v in tensors.items() if k.startswith("attr.")},
                   polygons=tensors.get("polygons"), material=meta.get("material"), up=str(meta.get("up", "y")), name=str(meta.get("name", "mesh")))
