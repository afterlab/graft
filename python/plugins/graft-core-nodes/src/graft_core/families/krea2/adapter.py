"""The Krea 2 network adapter: latents [B, 16, h, w] packed 2x2 into [B, h w / 4, 64] tokens (diffusers' order: channel,
then the 2x2 offsets), the entries' flat text states unflattened to [B, L, K, D]; entries of different lengths share a
call padded and masked (`batch_tokens = "pad"`). References on the entries (reference editing, `edit.py`) join the
sequence after the target."""

from __future__ import annotations

from typing import Any

import torch

from graft_core import patches
from graft_core.families.krea2.config import PATCH
from graft_core.families.krea2.edit import call_references
from graft_core.sampling.models import compute_dtype, context_of, keywords, taken


def pack(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    p = PATCH
    return x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _, channels = tokens.shape
    p = PATCH
    c = channels // (p * p)
    return tokens.reshape(b, h // p, w // p, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


class Krea2Adapter:
    batch_tokens = "pad"

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        self.reads = keywords(module, "hidden", "context", "timestep", "grid", "context_mask", "references", "patch_ctx")

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, c, h, w = x_in.shape
        if h % PATCH or w % PATCH:
            raise ValueError(f"Krea 2 latents need even sides (images a multiple of 16 pixels), got {w}x{h}")
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        cfg = self.module.cfg
        flat, mask = context_of(entries, b, self.batch_tokens)
        context = flat.to(dev, dt).unflatten(-1, (cfg.text_layers, cfg.text_dim))
        tokens = pack(x_in.to(dev, dt))
        timestep = t.to(dev).float().reshape(-1)[:1].expand(nb) if t.ndim == 0 or t.numel() == 1 else t.to(dev).float().reshape(nb)
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, c, h, w)})
        refs = call_references(entries, b, h, w, pack)
        if refs is not None:
            pctx.extras["reference_tokens"] = refs["tokens"].shape[1]
        out = self.module(tokens, context, timestep.to(dt), (h // PATCH, w // PATCH), context_mask=None if mask is None else mask.to(dev) > 0,
                          references=refs, patch_ctx=pctx, **taken(extra, self.reads))
        return unpack(out.float(), h, w)
