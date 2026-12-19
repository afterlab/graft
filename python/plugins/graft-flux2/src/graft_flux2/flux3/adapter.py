"""The FLUX 3 network call (`FamilySpec.adapter`): one transformer forward on a batch of conditioning entries.

Latents are the FLUX.2 VAE's model space `[B, 128, H/16, W/16]`, so a token is one latent cell: `[B, h * w, 128]` in
row-major order. Position ids are diffusers' `_prepare_image_ids`: `(t, h, w, l) = (0, row / 2, col / 2, l)` (the release's
image RoPE scale 0.5) with `l = 0` for the generated image and `-1, -2, ...` for the references (`conditioning.references`,
seam SM3, in the order the Reference latent nodes added them), text `(0, 0, 0, i)`. References run as the network's
`image_cond` mode (their own mode blocks, modulated at time 0) and produce no output. A flow-map (step-distilled) network
also takes the time the step jumps to: the network's `flux3_target` attribute, set before every call by the
`flux3.schedule` sampler hook from the run's schedule (the next sigma after the current one). It is not passed in the call's
extra arguments, which the step cache keys its streams by.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.conditioning import references
from graft_core.patches import PatchContext
from graft_core.sampling.models import expand_batch

IMAGE_ROPE_SCALE = 0.5
TARGET = "flux3_target"  # attribute of the network module the schedule hook sets


def pack(latent: torch.Tensor) -> torch.Tensor:
    """`[B, C, h, w]` -> `[B, h * w, C]`."""
    b, c, h, w = latent.shape
    return latent.reshape(b, c, h * w).permute(0, 2, 1)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _, c = tokens.shape
    return tokens.permute(0, 2, 1).reshape(b, c, h, w)


def image_ids(h: int, w: int, l_coord: int = 0) -> torch.Tensor:
    """`[h * w, 4]` float ids `(0, row * 0.5, col * 0.5, l)` (diffusers `_prepare_image_ids`)."""
    ids = torch.cartesian_prod(torch.arange(1), torch.arange(h), torch.arange(w), torch.tensor([l_coord])).to(torch.float32)
    ids[:, 1:3] = ids[:, 1:3] * IMAGE_ROPE_SCALE
    return ids


def text_ids(length: int) -> torch.Tensor:
    """`[L, 4]` float ids `(0, 0, 0, i)`."""
    return torch.cartesian_prod(torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length)).to(torch.float32)


def reference_tokens(refs: list[torch.Tensor]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """The references as one token sequence and its ids (`l = -1, -2, ...`), or (None, None)."""
    if not refs:
        return None, None
    tokens = [pack(r) for r in refs]
    ids = [image_ids(r.shape[-2], r.shape[-1], -(1 + i)) for i, r in enumerate(refs)]
    return torch.cat(tokens, dim=1), torch.cat(ids, dim=0)


class Flux3Adapter:
    """`(x_in [n * B, 128, h, w], t, entries, extra) -> velocity [n * B, 128, h, w]` in float32."""

    def __init__(self, network: torch.nn.Module, device: torch.device, *, dtype: torch.dtype = torch.bfloat16):
        self.network, self.device, self.dtype = network, device, dtype
        config = network.config
        self.flow_map = bool(config.flow_map)
        self.text_width = int(config.joint_attention_dim)

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, _, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        lengths = {int(e.cross_attn.shape[1]) for e in entries}
        widths = {int(e.cross_attn.shape[-1]) for e in entries}
        if widths != {self.text_width}:
            raise g.UserError(f"this FLUX 3 model takes text conditioning {self.text_width} wide, got {sorted(widths)}: encode the "
                              "prompt with Text encode (FLUX 3) and the Qwen3-VL-4B text encoder")
        if len(lengths) != 1:
            raise g.UserError(f"conditioning entries of different lengths {sorted(lengths)} in one call")
        extra = dict(extra or {})
        target = getattr(self.network, TARGET, None) if self.flow_map else None
        if self.flow_map and target is None:
            raise g.UserError("a step-distilled FLUX 3 model needs the time each step jumps to: load it with Load FLUX 3 model "
                              "(its sampler hook passes the schedule)")
        context = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(dev, dt)
        tokens = pack(x_in)
        refs = [r.to(x_in) for r in references.latents(entries, b)]
        cond, cond_ids = reference_tokens(refs)
        timestep = t.reshape(-1)[:1].expand(nb).to(dev)
        ctx = PatchContext(t=t, entries=entries, extras={"img_tokens": h * w, "txt_tokens": context.shape[1],
                                                         "ref_tokens": 0 if cond is None else cond.shape[1], "extensions": extra})
        out = self.network(
            hidden_states=tokens.to(dev, dt),
            encoder_hidden_states=context,
            timestep=timestep,
            img_ids=image_ids(h, w).to(dev),
            txt_ids=text_ids(context.shape[1]).to(dev),
            image_cond_hidden_states=None if cond is None else cond.to(dev, dt),
            image_cond_ids=None if cond_ids is None else cond_ids.to(dev),
            target_timestep=torch.full((nb,), float(target), device=dev) if self.flow_map else None,
            patch_ctx=ctx,
        )
        return unpack(out.float(), h, w)
