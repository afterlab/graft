"""The Pixal3D image prompt: the prepared views and their cameras."""

from __future__ import annotations

from typing import Any

import graft as g
import numpy as np
import torch

from graft_3d.mesh.mesh import digest

PROMPT_KIND = "graft.mesh3d.pixal3d_prompt"


@g.opaque(PROMPT_KIND)
class Pixal3DPrompt:
    """`pixels [V, H, W, 4]` (uint8 RGBA; view 0 is the main view), the projection matrices `c2w [V, 4, 4]` (the main view
    snapped onto the front camera), horizontal fields of view `fov [V]` (radians) and the object scale. `mode` `single`:
    the main view is already cropped and composited on black (the release's single-image preparation); `multi`: the views
    are framed as given and are premultiplied by their alpha after resizing (its multi-view preparation)."""

    def __init__(self, pixels: torch.Tensor, c2w: torch.Tensor, fov: torch.Tensor, mesh_scale: float, mode: str):
        pixels = torch.as_tensor(pixels).detach().to("cpu", torch.uint8)
        c2w = torch.as_tensor(c2w).detach().to("cpu", torch.float32)
        fov = torch.as_tensor(fov).detach().to("cpu", torch.float32).reshape(-1)
        if pixels.ndim != 4 or pixels.shape[-1] != 4 or c2w.shape != (pixels.shape[0], 4, 4) or fov.shape[0] != pixels.shape[0]:
            raise ValueError(f"Pixal3D prompt: pixels {tuple(pixels.shape)}, cameras {tuple(c2w.shape)}, fov {tuple(fov.shape)} do not fit")
        if mode not in ("single", "multi"):
            raise ValueError(f"Pixal3D prompt mode must be single or multi, got {mode!r}")
        self.pixels, self.c2w, self.fov, self.mesh_scale, self.mode = pixels.contiguous(), c2w.contiguous(), fov, float(mesh_scale), mode

    @property
    def views(self) -> int:
        return int(self.pixels.shape[0])

    def images(self, size: int) -> torch.Tensor:
        """`[V, 3, size, size]` float images in 0..1, resized as the release does (Lanczos)."""
        from PIL import Image

        out = []
        for view in self.pixels.numpy():
            if self.mode == "multi":
                arr = np.array(Image.fromarray(view, "RGBA").resize((size, size), Image.Resampling.LANCZOS)).astype(np.float32) / 255
                rgb = arr[:, :, :3] * arr[:, :, 3:4]
            else:
                rgb = np.array(Image.fromarray(view[:, :, :3], "RGB").resize((size, size), Image.Resampling.LANCZOS)).astype(np.float32) / 255
            out.append(torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1))
        return torch.stack(out)

    def __repr__(self) -> str:
        return f"Pixal3DPrompt({self.mode}, {self.views} view(s) {self.pixels.shape[2]}x{self.pixels.shape[1]}, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"pixels": self.pixels, "c2w": self.c2w, "fov": self.fov}, {"mesh_scale": self.mesh_scale, "mode": self.mode}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Pixal3DPrompt":
        return cls(tensors["pixels"], tensors["c2w"], tensors["fov"], float(meta["mesh_scale"]), str(meta["mode"]))
