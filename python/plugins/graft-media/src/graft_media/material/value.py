"""`Opaque<graft.media.material>`: one PBR material.

Maps are float32 0..1 of one size: `base_color [H, W, 3]` (sRGB), `normal [H, W, 3]` (a tangent-space normal map, its green
up the picture for `opengl`, down for `directx`), `height [H, W]` (saved as 16-bit), `roughness [H, W]`, `ao [H, W]` and,
where the material has one, `metallic [H, W]`. `tiling` is how often the material repeats across a surface.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

KIND = "graft.media.material"
CONVENTIONS = ("opengl", "directx")
MAX_TILING = 16
MAX_SIDE = 8192
#: The maps in the order of the saved files; `metallic` is the only optional one.
MAPS = ("basecolor", "normal", "height", "roughness", "ao", "metallic")
COLOR_MAPS = ("basecolor", "normal")


@g.opaque(KIND)
class Material:
    def __init__(self, maps: dict[str, torch.Tensor], normal_convention: str = "opengl", tiling: int = 1):
        if normal_convention not in CONVENTIONS:
            raise g.UserError(f"normal_convention must be one of {list(CONVENTIONS)}, got {normal_convention!r}")
        if not 1 <= int(tiling) <= MAX_TILING:
            raise g.UserError(f"tiling must be 1 to {MAX_TILING}, got {tiling}")
        missing = [m for m in MAPS[:-1] if m not in maps]
        if missing or any(m not in MAPS for m in maps):
            raise ValueError(f"material: maps must be {list(MAPS[:-1])} and optionally 'metallic', got {sorted(maps)}")
        size = tuple(maps["basecolor"].shape[:2])
        if not (1 <= min(size) and max(size) <= MAX_SIDE):
            raise g.UserError(f"material maps must be 1 to {MAX_SIDE} px, got {size[1]} x {size[0]}")
        self.maps: dict[str, torch.Tensor] = {}
        for name in MAPS:
            if name not in maps:
                continue
            t = maps[name].detach().to("cpu", torch.float32)
            if tuple(t.shape) != (size + (3,) if name in COLOR_MAPS else size):
                raise ValueError(f"material: the {name} map is {tuple(t.shape)}, the base colour {size}")
            self.maps[name] = t.clamp(0, 1).contiguous()
        self.normal_convention, self.tiling = normal_convention, int(tiling)

    @property
    def height(self) -> int:
        return int(self.maps["basecolor"].shape[0])

    @property
    def width(self) -> int:
        return int(self.maps["basecolor"].shape[1])

    def __repr__(self) -> str:
        return f"Material({self.width}x{self.height}, {', '.join(self.maps)}, {self.normal_convention}, tiling {self.tiling})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return dict(self.maps), {"normal_convention": self.normal_convention, "tiling": self.tiling}

    @classmethod
    def from_bundle(cls, tensors: dict[str, torch.Tensor], meta: dict[str, Any]) -> "Material":
        return cls(tensors, meta["normal_convention"], meta["tiling"])
