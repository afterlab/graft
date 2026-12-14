"""Model loaders for the SDXL components: rebuild a module from its descriptor (python-sdk.md section 4).

Each loader reads only the tensors under its prefixes, so a component that left the manager (the `mmap`
tier, a worker restart) comes back without reading the rest of the checkpoint. `SdxlTextEncoders` holds
both CLIP towers as one manager entry because they are always used together.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from torch import nn

from graft_core.loading import sdxl as ckpt
from graft_core.loading.state_dict import open_state_dict, select_prefix
from graft_core.loading.vae import load_vae
from graft_core.sdxl.descriptors import CLIP_LOADER, UNET_LOADER, VAE_LOADER, torch_dtype

VAE_PREFIXES = ("first_stage_model.", "vae.", "ae.")


class SdxlTextEncoders(nn.Module):
    """CLIP-L and OpenCLIP bigG, the two text towers of an SDXL checkpoint."""

    def __init__(self, clip_l: nn.Module, clip_g: nn.Module):
        super().__init__()
        self.clip_l, self.clip_g = clip_l, clip_g


@g.model_loader(UNET_LOADER)
def load_unet(descriptor: dict[str, Any]) -> nn.Module:
    state = open_state_dict(descriptor["path"], prefixes=[ckpt.UNET_PREFIX])
    return ckpt.build_unet(state, device="cpu", dtype=torch_dtype(descriptor["dtype"]))


@g.model_loader(CLIP_LOADER)
def load_text_encoders(descriptor: dict[str, Any]) -> SdxlTextEncoders:
    state = open_state_dict(descriptor["path"], prefixes=[ckpt.CLIP_L_PREFIX, ckpt.CLIP_G_PREFIX])
    dtype = torch_dtype(descriptor["dtype"])
    parts, _ = ckpt.split_by_prefix(state, {"clip_l": ckpt.CLIP_L_PREFIX, "clip_g": ckpt.CLIP_G_PREFIX}, strip=False)
    return SdxlTextEncoders(
        ckpt.build_clip_l(ckpt.strip_prefix(parts["clip_l"], ckpt.CLIP_L_PREFIX), device="cpu", dtype=dtype),
        ckpt.build_clip_g(parts["clip_g"], device="cpu", dtype=dtype),
    )


@g.model_loader(VAE_LOADER)
def load_kl_vae(descriptor: dict[str, Any]) -> nn.Module:
    """A KL autoencoder from a checkpoint or a standalone file (SD family or FLUX AE, picked by layout)."""
    state = select_prefix(open_state_dict(descriptor["path"], prefixes=None if descriptor.get("standalone") else [ckpt.VAE_PREFIX]),
                          VAE_PREFIXES)
    vae, layout = load_vae(state, device="cpu", dtype=torch_dtype(descriptor["dtype"]))
    if "scaling_factor" in descriptor:  # an SD 1.x autoencoder (0.18215) in the SDXL-shaped config
        vae.register_to_config(scaling_factor=float(descriptor["scaling_factor"]))
    if not layout.encoder:
        # The encoder side is still on the meta device, which the model manager cannot move: a decoder-only
        # file keeps only what it can run (the node refuses to encode with it, `can_encode` is false).
        vae.encoder = vae.quant_conv = None
    return vae
