"""The Qwen-Image network call (NetworkAdapter): latents `[B, 16, h, w]` packed 2x2 into tokens, the flow time as the
timestep (the network scales it by 1000), the prediction unpacked back to `[B, 16, h, w]`.

Entries of different text lengths share a call padded and masked (`batch_tokens = "pad"`): masked keys leave the
other tokens' attention unchanged and the text positions start after the image's, so padding does not move them.
True CFG rescales per packed token (`token_patch` 2x2, the default). An odd latent side is padded circularly to
even and cropped back.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from graft_core import patches
from graft_core.families.qwen_image.network import pack, unpack
from graft_core.sampling.models import compute_dtype, context_of


class QwenImageAdapter:
    batch_tokens = "pad"
    token_patch = (1, 2, 2)

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, _, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        context, mask = context_of(entries, b, self.batch_tokens)
        context = context.to(dev, dt)
        if mask is not None:
            mask = mask.to(dev) > 0.5
            if bool(mask.all()):
                mask = None
        x = x_in.to(dev, dt)
        ph, pw = h % 2, w % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="circular")
        hh, ww = x.shape[-2], x.shape[-1]
        tokens = pack(x)
        t = torch.as_tensor(t, device=dev).float()
        timestep = t.reshape(-1)[:1].expand(nb) if t.numel() == 1 else t.reshape(nb)
        shapes = [[(1, hh // 2, ww // 2)]] * nb
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, x.shape[1], hh, ww)})
        extra = {k: v for k, v in (extra or {}).items() if k in ("controlnet_block_samples", "attention_kwargs")}
        out = self.module(tokens, context, mask, timestep, shapes, patch_ctx=pctx, **extra)[0]
        return unpack(out.float(), hh, ww)[..., :h, :w]
