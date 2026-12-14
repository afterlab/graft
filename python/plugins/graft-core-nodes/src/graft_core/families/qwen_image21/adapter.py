"""The Qwen-Image 2.1 network call (NetworkAdapter): latents [B, 64, h, w] as row-major tokens after the text, the
model time as the timestep (the network scales it by 1000), the prediction back as [B, 64, h, w].

Entries of different text lengths are never batched together (`batch_tokens` unset): the reference runs each prompt
at its own length, and padding would move the image's positions. The prefix KV cache is kept per run (one adapter per
sampler run) and per group of entries, so a later step reuses the text keys and values of the first.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core import patches
from graft_core.families.qwen_image21.network import KVCache
from graft_core.sampling.models import _expand, compute_dtype


class QwenImage21Adapter:
    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        self.kv_cache = bool(descriptor.get("kv_cache", True)) and module.causal_condition
        self.caches: dict[tuple, KVCache] = {}

    def _cache(self, entries: list[Any], shape: tuple[int, ...]) -> KVCache | None:
        if not self.kv_cache:
            return None
        key = (tuple(id(e) for e in entries), shape)
        cache = self.caches.get(key)
        if cache is None:
            cache = self.caches[key] = KVCache(len(self.module.transformer_blocks))
        return cache

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, c, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        context = torch.cat([_expand(e.cross_attn, b) for e in entries]).to(dev, dt)
        tokens = x_in.to(dev, dt).reshape(nb, c, h * w).transpose(1, 2)
        timestep = t.to(dev).float().reshape(-1)[:1].expand(nb) if t.ndim == 0 or t.numel() == 1 else t.to(dev).float().reshape(nb)
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, c, h, w)})
        out = self.module(tokens, context, timestep, [(1, h, w)], cache=self._cache(entries, tuple(x_in.shape)), patch_ctx=pctx,
                          **(extra or {}))
        return out.float().transpose(1, 2).reshape(nb, c, h, w)
