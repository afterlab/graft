"""VAE encode and decode of one tile through the model manager.

A `Vae<A>` handle's manager entry holds a diffusers `AutoencoderKL`. Latents are in model space,
`(z - shift) * scale`, as everywhere else; the encoder uses the distribution mean, so a tile encodes the same
way every time.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import graft as g
import torch

from graft_core.components.vae.registry import DEFAULT, vae_for
from graft_core.loading.vae import decode as vae_decode


class TileCodec:
    def __init__(self, ctx: g.Context, vae: g.ModelHandle, *, tiled_decode: bool):
        if not vae.descriptor.get("can_encode", True):
            raise g.UserError("vae.no_encoder: this VAE has no encoder, so it cannot encode tiles for the upscale")
        self.ctx, self.handle, self.tiled_decode = ctx, vae, tiled_decode
        self.entry = ctx.models.materialize(vae)
        # A registered VAE other than the KL autoencoder (FLUX.2's patchified one) encodes and decodes through its own functions.
        named = vae.descriptor.get("vae")
        self.custom = vae_for(vae.descriptor) if (named and named != DEFAULT) or vae.descriptor.get("seamless") else None

    @contextmanager
    def active(self) -> Iterator["TileCodec"]:
        """Keep the VAE resident for the whole upscale."""
        with self.ctx.models.use(self.entry):
            yield self

    @property
    def vae(self):
        return self.entry.module

    @torch.inference_mode()
    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """`[1, 3, H, W]` in 0..1 (H and W multiples of the family's pixel multiple) to a model-space latent."""
        vae = self.vae
        if self.custom is not None:
            return self.custom.encode(vae, image, check=self.ctx.check_cancelled)
        x = (image.to(g.module_device(vae), next(vae.encoder.parameters()).dtype) * 2.0 - 1.0)
        z = vae.encode(x).latent_dist.mean.float()
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        return (z - shift) * vae.config.scaling_factor

    @torch.inference_mode()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """A model-space latent to `[1, 3, H, W]` in 0..1 on the CPU, through the VAE's own tiling when asked."""
        vae = self.vae
        if self.custom is not None:
            return self.custom.decode(vae, latent, tile=1024 if self.tiled_decode else None, overlap=128, check=self.ctx.check_cancelled)
        was = bool(getattr(vae, "use_tiling", False))
        if self.tiled_decode and not was:
            vae.enable_tiling()
        try:
            return vae_decode(vae, latent, check=self.ctx.check_cancelled)
        finally:
            if self.tiled_decode and not was:
                vae.disable_tiling()
