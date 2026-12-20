"""The FLUX.2 network call (`FamilySpec.adapter`): one transformer forward on a batch of conditioning entries.

Latents are the VAE's model space `[B, 128, H/16, W/16]` (already 2x2-patchified by the FLUX.2 VAE), so a token is one
latent cell: `[B, h * w, 128]` in row-major order, ids `(t, h, w, l) = (0, row, col, 0)`. Text tokens get ids
`(0, 0, 0, i)`. Reference latents (`conditioning.references`, seam SM3) are appended after the target's tokens with the
FLUX.2 time offsets 10, 20, 30 ... on the first axis, as diffusers' `Flux2KleinPipeline` does; the prediction is read
back for the target tokens only. klein has no guidance embedder (CFG is the sampler's); dev embeds the distilled
guidance value of the entry (`extras["guidance"]`, set by Flux2Guidance, 4 when absent).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.toolkit import references
from graft_core.toolkit.sampling import PatchContext, expand_batch

DEFAULT_GUIDANCE = 4.0


def pack(latent: torch.Tensor) -> torch.Tensor:
    """`[B, C, h, w]` -> `[B, h * w, C]`."""
    b, c, h, w = latent.shape
    return latent.reshape(b, c, h * w).permute(0, 2, 1)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _, c = tokens.shape
    return tokens.permute(0, 2, 1).reshape(b, c, h, w)


def latent_ids(h: int, w: int, t: int = 0) -> torch.Tensor:
    """`[h * w, 4]` ids `(t, row, col, 0)`."""
    return torch.cartesian_prod(torch.tensor([t]), torch.arange(h), torch.arange(w), torch.arange(1))


def text_ids(length: int) -> torch.Tensor:
    """`[L, 4]` ids `(0, 0, 0, i)`."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length))


def _ref_ids(latent: torch.Tensor, offset: int) -> torch.Tensor:
    return latent_ids(latent.shape[-2], latent.shape[-1], offset)


class Flux2Adapter:
    """`(x_in [n * B, 128, h, w], t, entries, extra) -> prediction [n * B, 128, h, w]` in float32."""

    def __init__(self, network: torch.nn.Module, device: torch.device, *, dtype: torch.dtype = torch.bfloat16):
        self.network, self.device, self.dtype = network, device, dtype
        config = network.config
        self.guidance = bool(config.guidance_embeds)
        self.text_width = int(config.joint_attention_dim)
        self.reads = ("guidance",) if self.guidance else ()

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, _, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        lengths = {int(e.cross_attn.shape[1]) for e in entries}
        widths = {int(e.cross_attn.shape[-1]) for e in entries}
        if widths != {self.text_width}:
            raise g.UserError(f"this FLUX.2 model takes text conditioning {self.text_width} wide, got {sorted(widths)}: encode the prompt "
                              "with the text encoder of this model (klein 4B: Qwen3-4B, klein 9B: Qwen3-8B, dev: Mistral-Small-3)")
        if len(lengths) != 1:
            raise g.UserError(f"positive and negative conditioning have different lengths {sorted(lengths)}: encode both with the "
                              "same max_length")
        context = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(dev, dt)
        tokens = pack(x_in)
        ids = latent_ids(h, w)
        refs = [r.to(x_in) for r in references.latents(entries, b)]
        ref_tokens, ref_ids = references.sequence(refs, pack, _ref_ids, "flux2")
        if ref_tokens is not None:
            tokens = torch.cat([tokens, ref_tokens], dim=1)
            ids = torch.cat([ids, ref_ids], dim=0)
        guidance = None
        if self.guidance:
            guidance = torch.cat([torch.full((b,), float(e.extras.get("guidance", DEFAULT_GUIDANCE))) for e in entries]).to(dev)
        ctx = PatchContext(t=t, entries=entries, extras={"img_tokens": h * w, "txt_tokens": context.shape[1],
                                                         "ref_tokens": 0 if ref_tokens is None else ref_tokens.shape[1],
                                                         "extensions": dict(extra or {})})
        out = self.network(
            hidden_states=tokens.to(dev, dt),
            encoder_hidden_states=context,
            timestep=t.reshape(-1)[:1].expand(nb).to(dev),
            img_ids=ids.to(dev),
            txt_ids=text_ids(context.shape[1]).to(dev),
            guidance=guidance,
            patch_ctx=ctx,
        )
        return unpack(out[:, : h * w].float(), h, w)
