"""The SD 1.x network call: cross attention [B, T, 768] only (no pooled text, no size conditioning)."""

from __future__ import annotations

from typing import Any

import torch

from graft_core.sampling.models import compute_dtype, expand_batch, keywords, taken


class Sd15Adapter:
    regional_attention = "cross"  # regional prompts couple at the cross-attention calls (sampling/ext/regional)

    def __init__(self, unet: torch.nn.Module, device: torch.device):
        self.unet, self.device = unet, device
        self.dtype = compute_dtype("discrete", unet, {})
        self.reads = keywords(unet, "sample", "timestep", "encoder_hidden_states", "return_dict")

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        b = x_in.shape[0] // len(entries)
        dev, dt = self.device, self.dtype
        context = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(dev, dt)
        timestep = t.to(dev).float().expand(x_in.shape[0])
        return self.unet(x_in.to(dt), timestep, encoder_hidden_states=context, **taken(extra, self.reads)).sample.float()
