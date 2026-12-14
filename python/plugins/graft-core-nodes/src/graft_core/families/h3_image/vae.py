"""MiniMax H3-Image VAE: the H3 video encoder run over one frame, and a 24-layer 2-D ViT decoder (f16, 24 channels).

Spatial tiling (256 px tiles, 64 px minimum overlap) is on by default, as upstream. The file carries no latent
statistics; its encoder and `quant_conv` are bit-identical to the H3 video VAE's, so the video VAE's statistics are used.

Ported from diffusers `autoencoder_kl_minimax_h3_image.py` (Apache-2.0, Copyright The MiniMax and HuggingFace Teams;
families/h3/configs/minimax_h3/SOURCE.md).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.families.h3 import vae_parts as P
from graft_core.families.h3 import video_vae as V

VAE_ID = "h3_image"
LOADER = "graft_core.h3_image_vae"


class H3ImageVAE(nn.Module):
    spatial = V.SPATIAL

    def __init__(self, enc: dict, dec: dict):
        super().__init__()
        latent = dec["latent"]
        self.encoder = P.Encoder3d(**enc)
        self.quant_conv = nn.Conv3d(2 * latent, 2 * latent, 1)
        self.post_quant_conv = nn.Conv2d(latent, latent, 1)
        self.decoder = P.ViTDecoder(**dec)
        self.register_buffer("latents_mean", torch.tensor(V.LATENTS_MEAN[:latent]))
        self.register_buffer("latents_std", torch.tensor(V.LATENTS_STD[:latent]))


def _pixel_stats(device):
    return (torch.tensor(P.IMAGENET_MEAN, device=device).view(1, 3, 1, 1), torch.tensor(P.IMAGENET_STD, device=device).view(1, 3, 1, 1))


def encode(module: H3ImageVAE, pixels: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Pixels 0..1 `[B, 3, H, W]` -> normalised latents `[B, C, H / 16, W / 16]` (posterior mean)."""
    dev = module.quant_conv.weight.device
    mean, std = _pixel_stats(dev)
    x = (pixels.to(dev, torch.float32) - mean) / std
    tile, overlap = P.tile_geometry(tile, overlap, V.SPATIAL)

    def run(t):
        return module.quant_conv(module.encoder(t[:, :, None]))[:, :, -1]

    out = torch.cat([P.tiled(run, xi, tile=tile, overlap=overlap, ratio=V.SPATIAL, scale=1, check=check) for xi in x.split(1)])
    mu = out.chunk(2, dim=1)[0]
    return (mu - module.latents_mean.view(1, -1, 1, 1)) / module.latents_std.view(1, -1, 1, 1)


def decode(module: H3ImageVAE, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Normalised latents `[B, C, h, w]` -> pixels 0..1 `[B, 3, 16h, 16w]`."""
    dev = module.post_quant_conv.weight.device
    z = samples.to(dev, torch.float32) * module.latents_std.view(1, -1, 1, 1) + module.latents_mean.view(1, -1, 1, 1)
    tile, overlap = P.tile_geometry(tile, overlap, V.SPATIAL)

    def run(t):
        return module.decoder(module.post_quant_conv(t), check).float()

    image = torch.cat([P.tiled(run, zi, tile=tile, overlap=overlap, ratio=V.SPATIAL, scale=V.SPATIAL, check=check) for zi in z.split(1)])
    mean, std = _pixel_stats(dev)
    return (image * std + mean).clamp(0, 1)


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if V.kind_of(shapes) != "image":
        return None
    _, dec = V.configs(shapes, axes=2)
    return {"arch": "h3_image", "latent_channels": dec["latent"], "can_encode": True,
            "label": f"MiniMax H3-Image VAE ({dec['layers']}-layer decoder)"}


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> H3ImageVAE:
    from graft_core.family.descriptor import torch_dtype

    state, _ = V.read_state(descriptor["path"])
    enc, dec = V.configs({k: tuple(v.shape) for k, v in state.items()}, axes=2)
    with torch.device("meta"):
        module = H3ImageVAE(enc, dec)
    module = V.assign(module, state, torch_dtype(descriptor.get("dtype", "bf16")), name=descriptor.get("name", "VAE"))
    module.latents_mean = torch.tensor(V.LATENTS_MEAN[:dec["latent"]], dtype=torch.float32)
    module.latents_std = torch.tensor(V.LATENTS_STD[:dec["latent"]], dtype=torch.float32)
    return module.eval().requires_grad_(False)
