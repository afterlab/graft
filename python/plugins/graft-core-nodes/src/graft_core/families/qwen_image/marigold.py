"""Marigold v2 on Qwen-Image-Edit 2509: a picture to one map of its surface in one step.

The picture's latent goes into the network as it is, without noise, as if it were half way (t = 0.5), beside a prompt that is
stored with the model; the velocity it answers points to the map's latent, so the map is `latent - velocity` in one full step
(`one_step`; the training's 499 / 1000, which its bf16 arithmetic rounds to 0.5). What the map means is in the LoRA, the prompt
and the autoencoder's decoder; `MAPS` says which belong together in Comfy Tatami. The decoded pictures then become maps
(`unit_normals`, `srgb`, `inverted_range`, `grey`).

In sampler terms this is an image-to-image velocity model run over the sigmas 0.5 and 0 with noise off. Tatami's workflow also
sets a flow shift of 1.73; a shift bends the sigmas a scheduler makes, and here they are given, so it changes nothing.

Adapted from huawei-bayerlab/marigold-v2 (Apache-2.0); see SOURCE.md.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import graft as g
import torch

SIGMAS = (0.5, 0.0)
SHIFT = 1.73
EPS = 1e-6


def one_step(network: Callable[..., torch.Tensor], latent: torch.Tensor, conditioning: g.ConditioningValue) -> torch.Tensor:
    """The map's latent [B, 16, h, w] for a picture's. `network` is the family's adapter: (x, t, entries) -> velocity."""
    velocity = network(latent, torch.tensor(SIGMAS[0]), conditioning.entries[:1])
    return latent - velocity.to(latent)


def unit_normals(picture: torch.Tensor) -> torch.Tensor:
    """A decoded normal picture [B, H, W, 3] in 0..1 with every vector at length one (a vector of no length is the middle grey)."""
    v = picture.float() * 2.0 - 1.0
    length = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    return (torch.where(length > EPS, v / length.clamp_min(EPS), torch.zeros_like(v)) + 1.0) * 0.5


def srgb(picture: torch.Tensor) -> torch.Tensor:
    """Linear light in 0..1 as sRGB (IEC 61966-2-1)."""
    x = picture.float().clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(0.0031308) ** (1.0 / 2.4) - 0.055)


def grey(picture: torch.Tensor) -> torch.Tensor:
    """The mean of the channels in all three."""
    return picture.float().mean(dim=-1, keepdim=True).expand(*picture.shape[:-1], 3).contiguous()


def inverted_range(picture: torch.Tensor) -> torch.Tensor:
    """A decoded (log) depth as height: each picture's nearest point is 1 and its farthest 0."""
    d = grey(picture)
    low, high = d.amin(dim=(1, 2, 3), keepdim=True), d.amax(dim=(1, 2, 3), keepdim=True)
    return (high - d) / (high - low).clamp_min(EPS)


@dataclass(frozen=True)
class Map:
    """One map of Comfy Tatami: its LoRA's file, which model (prompt and VAE) it runs with, and what makes a map of the picture."""

    name: str
    lora: str
    model: str  # albedo | depth | normals
    finish: Callable[[torch.Tensor], torch.Tensor]


MAPS = (
    Map("base_color", "comfy_tatami_basecolor.safetensors", "albedo", srgb),
    Map("normal", "comfy_tatami_normal.safetensors", "normals", unit_normals),
    Map("height", "comfy_tatami_height.safetensors", "depth", inverted_range),
    Map("roughness", "comfy_tatami_roughness.safetensors", "albedo", grey),
    Map("ao", "comfy_tatami_ao.safetensors", "depth", grey),
)
MODELS = ("albedo", "depth", "normals")


def network_of(module: Any, device: Any, descriptor: dict[str, Any]) -> Callable[..., torch.Tensor]:
    """The network call `one_step` takes, from a loaded transformer."""
    from graft_core.families.qwen_image.adapter import QwenImageAdapter

    return QwenImageAdapter(module, device, descriptor)
