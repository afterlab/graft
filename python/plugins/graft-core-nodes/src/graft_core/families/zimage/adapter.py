"""The Z-Image network call for the shared sampler: model time sigma -> the reference's time 1 - sigma, its output
negated back to the flow velocity (noise - x0), one caption per entry (padding already removed by the recipe; an
entry's `attention_mask` extra trims it again when present)."""

from __future__ import annotations

from typing import Any

import torch

from graft_core.patches import PatchContext


def _caption(entry: Any, i: int) -> torch.Tensor:
    seq = entry.cross_attn
    seq = seq[i if seq.shape[0] > 1 else 0]
    mask = (entry.extras or {}).get("attention_mask")
    if mask is not None:
        m = torch.as_tensor(mask).reshape(-1, seq.shape[0])
        seq = seq[m[i if m.shape[0] > 1 else 0].to(seq.device).bool()]
    return seq


class ZImageAdapter:
    batch_tokens = "pad"  # captions of different lengths share a call: the network pads and masks them itself
    regional_attention = "image_first"  # joint attention over [image (2x2 packed, padded), caption]
    reads = ()

    def __init__(self, module: torch.nn.Module, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        self.module, self.device, self.dtype = module, device, dtype

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb = x_in.shape[0]
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        caps = [_caption(e, i).to(dev, dt) for e in entries for i in range(b)]
        sigma = t.to(dev).float().reshape(-1)
        sigma = sigma.expand(nb) if sigma.numel() == 1 else sigma
        ctx = PatchContext(t=sigma, entries=entries, extras={"extra": dict(extra or {})})
        out = self.module(x_in.to(dev, dt), 1.0 - sigma, caps, ctx)
        return -out.float()
