"""The FLUX.1 autoencoder: 16 latent channels, no quant convs, scale 0.3611 / shift 0.1159 (vendored
`flux-ae` config). Loading and decoding reuse `loading.vae`, which picks the FLUX config from the
layout; model-space latents are `(z - shift) * scale`.
"""

from __future__ import annotations

from pathlib import Path

import torch

from leaxer_core.loading.state_dict import open_state_dict
from leaxer_core.loading.vae import VaeLayout, VaeLayoutError, decode, load_vae

PREFIXES = ("first_stage_model.", "vae.", "ae.")

__all__ = ["decode", "load_flux_ae"]


def load_flux_ae(path: str | Path, *, device: str | torch.device, dtype: torch.dtype = torch.bfloat16):
    """`(vae, layout)` for a FLUX AE file; refuses SD-family VAEs (4 channels, quant convs)."""
    state = open_state_dict(path)
    for prefix in PREFIXES:
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            break
    vae, layout = load_vae(state, device=device, dtype=dtype)
    _require_flux(layout)
    return vae, layout


def _require_flux(layout: VaeLayout) -> None:
    if layout.latent_channels != 16 or layout.has_post_quant_conv:
        raise VaeLayoutError(
            f"not a FLUX autoencoder: {layout.latent_channels} latent channels, "
            f"post_quant_conv {'present' if layout.has_post_quant_conv else 'absent'}"
        )
