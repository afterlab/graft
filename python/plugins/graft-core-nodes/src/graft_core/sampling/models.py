"""Model adapters: one network call on a batch of conditioning entries, returning the raw prediction.

The model entry's module is the denoising network itself: a diffusers `UNet2DConditionModel` for the SD
family (kind `discrete`) or a `FluxTransformer2DModel` for FLUX.1 (kind `flow`). Every adapter takes
`x_in` already scaled by the model's c_in and repeated once per entry (`[n * B, C, h, w]`), the model
time and the `n` entries, and returns the prediction in float32, `[n * B, C, h, w]`. `extra` holds the merged keyword
arguments of the sampler extensions for this call (`extensions.merge`); None or {} is the plain call. The FLUX
transformer's own forward is used as it is (its double blocks keep the third attention output that the FLUX IP-Adapter
returns through its processors).
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core.flux.sampling import image_ids, pack, unpack
from graft_core.sampling.extensions import FLUX_LISTS

DEFAULT_GUIDANCE = 3.5
_DTYPES = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16,
           "fp32": torch.float32, "float32": torch.float32}


def _expand(t: torch.Tensor, b: int) -> torch.Tensor:
    return t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t


def size_ids(height: int, width: int, crop_top: int = 0, crop_left: int = 0, target: tuple[int, int] | None = None):
    """SDXL micro-conditioning: [orig_h, orig_w, crop_top, crop_left, target_h, target_w]."""
    th, tw = target or (height, width)
    return torch.tensor([[height, width, crop_top, crop_left, th, tw]], dtype=torch.float32)


def compute_dtype(kind: str, module: torch.nn.Module, descriptor: dict[str, Any]) -> torch.dtype:
    """The dtype the network computes in: the UNet's parameter dtype (fp16 for fp8 storage); FLUX the descriptor's
    `compute_dtype` (bf16 by default, whatever the storage: fp8, GGUF)."""
    if kind == "flow":
        return _DTYPES.get(str(descriptor.get("compute_dtype", "bf16")), torch.bfloat16)
    dtype = next(module.parameters()).dtype
    return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16


class UnetAdapter:
    """SDXL UNet: cross attention [B, T, 2048], pooled [B, 1280], `time_ids` from the entry (default: the
    latent's own size, no crop)."""

    def __init__(self, unet: torch.nn.Module, device: torch.device):
        self.unet, self.device = unet, device
        self.dtype = compute_dtype("discrete", unet, {})

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        b = x_in.shape[0] // len(entries)
        h, w = x_in.shape[-2] * 8, x_in.shape[-1] * 8
        dev, dt = self.device, self.dtype
        context = torch.cat([_expand(e.cross_attn, b) for e in entries]).to(dev, dt)
        pooled = torch.cat([_expand(e.pooled, b) for e in entries]).to(dev, dt)
        ids = torch.cat([_expand(torch.as_tensor(e.extras.get("time_ids", size_ids(h, w))).reshape(-1, 6), b)
                         for e in entries]).to(dev, dt)
        timestep = t.to(dev).float().expand(x_in.shape[0])
        out = self.unet(x_in.to(dt), timestep, encoder_hidden_states=context,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}, **(extra or {}))
        return out.sample.float()


class FluxAdapter:
    """FLUX.1 transformer: T5 sequence [B, L, 4096], CLIP-L pooled [B, 768], the distilled guidance from the
    entry (dev only; schnell has no guidance embedder), latents packed 2x2 with image ids."""

    def __init__(self, transformer: torch.nn.Module, device: torch.device, *, guidance: bool, dtype: torch.dtype = torch.bfloat16):
        self.transformer, self.device, self.guidance, self.dtype = transformer, device, guidance, dtype

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        kw = dict(extra or {})
        if any(k in kw for k in FLUX_LISTS):
            kw["controlnet_blocks_repeat"] = False  # each extension already expanded its residuals to every block
        nb, _, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        t5 = torch.cat([_expand(e.cross_attn, b) for e in entries]).to(dev, dt)
        pooled = torch.cat([_expand(e.pooled, b) for e in entries]).to(dev, dt)
        guidance = None
        if self.guidance:
            guidance = torch.cat([torch.full((b,), float(e.extras.get("guidance", DEFAULT_GUIDANCE)), device=dev) for e in entries])
        v = self.transformer(
            hidden_states=pack(x_in).to(dt),
            encoder_hidden_states=t5,
            pooled_projections=pooled,
            timestep=t.reshape(1).expand(nb).to(dev, dt),
            img_ids=image_ids(h, w).to(dev),
            txt_ids=torch.zeros(t5.shape[1], 3, device=dev),
            guidance=guidance,
            return_dict=False,
            **kw,
        )[0]
        return unpack(v.float(), h, w)


def adapter_for(kind: str, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any], *, guidance: bool):
    """The network adapter of the descriptor's family (`FamilySpec.adapter`); an arch no family registered gets
    the adapter of its sampling kind (UNet for discrete, FLUX for flow)."""
    from graft_core.family.registry import find_family

    family = find_family(str(descriptor.get("arch") or ""))
    if family is not None:
        return family.adapter(module, device, descriptor)
    if kind == "discrete":
        return UnetAdapter(module, device)
    return FluxAdapter(module, device, guidance=guidance, dtype=compute_dtype(kind, module, descriptor))
