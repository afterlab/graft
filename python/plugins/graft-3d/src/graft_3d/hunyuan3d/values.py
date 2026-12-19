"""Opaque values between the Hunyuan3D 2.1 nodes: the image conditioning and the shape latent."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_3d.mesh.mesh import digest

COND_KIND = "graft.mesh3d.hunyuan3d_cond"
LATENT_KIND = "graft.mesh3d.hunyuan3d_latent"


@g.opaque(COND_KIND)
class Hunyuan3DCond:
    """DINOv2 tokens `[1, L, C]` (float32) of one image prompt. The negative is zeros."""

    def __init__(self, tokens: torch.Tensor):
        tokens = torch.as_tensor(tokens).detach().to("cpu", torch.float32)
        if tokens.ndim != 3:
            raise ValueError(f"Hunyuan3D conditioning must be [B, L, C], got {tuple(tokens.shape)}")
        self.tokens = tokens.contiguous()

    def __repr__(self) -> str:
        return f"Hunyuan3DCond({tuple(self.tokens.shape)}, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"tokens": self.tokens}, {}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Hunyuan3DCond":
        return cls(tensors["tokens"])


@g.opaque(LATENT_KIND)
class Hunyuan3DLatent:
    """The shape latent `[1, N, C]` (float32) in the DiT's scale (the VAE divides by the scale factor)."""

    def __init__(self, latents: torch.Tensor):
        latents = torch.as_tensor(latents).detach().to("cpu", torch.float32)
        if latents.ndim != 3:
            raise ValueError(f"Hunyuan3D latent must be [B, N, C], got {tuple(latents.shape)}")
        self.latents = latents.contiguous()

    def stats(self) -> str:
        x = self.latents
        return f"{x.shape[1]} tokens x {x.shape[2]} ch, mean {x.mean():.4f}, std {x.std():.4f}, min {x.min():.3f}, max {x.max():.3f}"

    def __repr__(self) -> str:
        return f"Hunyuan3DLatent({tuple(self.latents.shape)}, {digest(*self.to_bundle())})"

    def to_bundle(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        return {"latents": self.latents}, {}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Hunyuan3DLatent":
        return cls(tensors["latents"])
