"""The Qwen-Image 2.1 network call (NetworkAdapter): latents [B, 64, h, w] as row-major tokens after the text, the
model time as the timestep (the network scales it by 1000), the prediction back as [B, 64, h, w].

Condition images (edit, multi-reference) ride on the conditioning entries: their latents as references
(`conditioning.references`, in picture order) and the text encoder's slot mask as the `SLOTS` extra. Their tokens go
before the target's (picture order), each picture its own image block.

Entries of different text lengths are never batched together (`batch_tokens` unset): the reference runs each prompt
at its own length, and padding would move the image's positions. Entries of one length but a different picture layout
(a positive with pictures, a negative without) run one at a time. The prefix KV cache (text and condition-image keys
and values) is kept per run (one adapter per sampler run) and per group of entries, so a later step reuses the first's.
"""

from __future__ import annotations

from typing import Any

import torch

from graft_core import patches
from graft_core.conditioning import references
from graft_core.families.qwen_image21.network import SLOT_TOKENS, KVCache
from graft_core.sampling.models import compute_dtype, expand_batch, keywords, taken

SLOTS = "qwen_image21.slots"  # [L] bool: the condition-image slots of the entry's text-encoder states


def layout(entry: Any) -> tuple:
    """What must match for entries to share a call: the slot mask and the condition latents' sizes."""
    slots = (entry.extras or {}).get(SLOTS)
    refs = references.of(entry)
    return (None if slots is None else tuple(slots.reshape(-1).tolist()), tuple(tuple(r.latent.shape[-2:]) for r in refs))


def check_slots(slots: torch.Tensor | None, shapes: list[tuple[int, int]]) -> None:
    """The slots reserved by the text encoder must hold the condition latents' tokens exactly."""
    want = sum(h * w for h, w in shapes)
    have = 0 if slots is None else int(slots.sum()) * SLOT_TOKENS
    if have != want:
        raise ValueError(f"the text encoder reserved {have} latent tokens for condition images, their latents have {want}; "
                         "encode the prompt and the pictures with the Qwen-Image 2.1 edit text encode node")


class QwenImage21Adapter:
    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        self.reads = keywords(module, "hidden", "context", "timestep", "img_shapes", "slot_mask", "cache", "patch_ctx")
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
        nb = x_in.shape[0]
        b = nb // len(entries)
        if len(entries) > 1 and len({layout(e) for e in entries}) > 1:
            ts = t.reshape(-1)
            parts = []
            for i, e in enumerate(entries):
                rows = slice(i * b, (i + 1) * b)
                parts.append(self(x_in[rows], ts[rows] if ts.numel() == nb else t, [e], extra))
            return torch.cat(parts)
        _, c, h, w = x_in.shape
        dev, dt = self.device, self.dtype
        context = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(dev, dt)
        target = x_in.to(dev, dt).reshape(nb, c, h * w).transpose(1, 2)
        refs = references.latents(entries, b)
        shapes = [tuple(r.shape[-2:]) for r in refs]
        slots = (entries[0].extras or {}).get(SLOTS)
        if refs or slots is not None:
            check_slots(slots, shapes)
        cond = [r.to(dev, dt).reshape(nb, r.shape[1], -1).transpose(1, 2) for r in refs]
        tokens = torch.cat([*cond, target], dim=1) if cond else target
        img_shapes = [*((1, rh, rw) for rh, rw in shapes), (1, h, w)]
        timestep = t.to(dev).float().reshape(-1)[:1].expand(nb) if t.ndim == 0 or t.numel() == 1 else t.to(dev).float().reshape(nb)
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, c, h, w)})
        out = self.module(tokens, context, timestep, img_shapes, None if slots is None else slots.to(dev),
                          cache=self._cache(entries, tuple(x_in.shape)), patch_ctx=pctx, **taken(extra, self.reads))
        return out.float().transpose(1, 2).reshape(nb, c, h, w)
