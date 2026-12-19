"""FLUX.1 ControlNet residuals for one transformer call on a batch of conditioning rows (contract section 8).

The sampler calls the FLUX transformer on `n` entries at once (`x_in` is `[n * B, 16, h, w]`, packed 2x2 into
tokens by the adapter). For every active control the ControlNet runs on its entry's rows with the same inputs the
transformer gets: packed latent, T5 sequence, CLIP-L pooled vector, model time and, for dev, the entry's distilled
guidance. Its outputs are expanded to the transformer's full block counts (19 double, 38 single) the way the
reference applies each layout, scaled by strength and the optional mask (on the token grid), and summed over
stacked controls; rows without an active control get zeros. The result is passed to the transformer as
`controlnet_block_samples` / `controlnet_single_block_samples` with `controlnet_blocks_repeat=False`.

- XLabs (`flux_xlabs`): the hint is pixels in -1..1 at the latent's pixel size (the ControlNet's own
  `input_hint_block` downsamples it); its few double-block residuals are repeated over the transformer's blocks
  in turn (block i gets residual `i % n`), as the reference repeats the residual tuple.
- diffusers (`flux_diffusers`): the hint is the VAE latent of the map at the sampling size, packed like the
  latent (encoded once per run before sampling, `encode_latent_hints`); residual j covers the blocks
  `j * ceil(19 / n)` onwards (block i gets residual `i // ceil(19 / n)`); a union model with a mode embedder
  gets `controlnet_mode` from the control's type.
- Untouched blocks share one zero tensor; when no control touches the single blocks that key is left out.
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch

from graft_control import hint as hints
from graft_control.control_base import ControlsBase, Group, expand_rows, ident
from graft_control.controls import Control, controls_of
from graft_control.loaders.flux_controlnet import FAMILY_XLABS, FLUX_FAMILIES
from graft_core.toolkit.sampling import flux_image_ids as image_ids, flux_pack as pack

DOUBLE, SINGLE, REPEAT = "controlnet_block_samples", "controlnet_single_block_samples", "controlnet_blocks_repeat"
MAIN_DOUBLE, MAIN_SINGLE = 19, 38
DEFAULT_GUIDANCE = 3.5  # of an entry without a guidance value, as the sampler gives the model


def block_sources(n: int, total: int, family: str) -> list[int]:
    """For each of the transformer's `total` blocks, the ControlNet residual it receives (module docstring)."""
    if family == FAMILY_XLABS:
        return [i % n for i in range(total)]
    step = math.ceil(total / n)
    return [i // step for i in range(total)]


def latent_key(c: Control, width: int, height: int) -> tuple:
    return (ident(c.hint), c.resize, width, height)


def encode_latent_hints(ctx: Any, rows: list[g.CondEntry], latent_shape: tuple[int, ...], region: Any) -> dict[tuple, torch.Tensor]:
    """VAE latents (packed, `[B or 1, tokens, 64]` float32 CPU) of the hints of every diffusers-layout FLUX control
    with a non-zero strength, at the sampling size; each control's VAE is used once and released."""
    from graft_core.toolkit.family import vae_encode

    _, _, h, w = latent_shape
    out: dict[tuple, torch.Tensor] = {}
    for entry in rows:
        for c in controls_of(entry):
            if c.family == FAMILY_XLABS or c.strength == 0.0 or latent_key(c, w * 8, h * 8) in out:
                continue
            if not c.vae:
                raise g.UserError("a FLUX ControlNet in the diffusers layout needs ApplyControlNet's vae input (its hint is a VAE latent)")
            handle = g.ModelHandle(descriptor=c.vae, key=c.vae["key"], arch=c.vae["arch"])
            vae = ctx.models.materialize(handle)
            pixels = hints.prepare(c.hint, w * 8, h * 8, c.resize, region)
            with ctx.models.use(vae):
                latent = vae_encode(vae.module, pixels)
            if latent.shape[1] != 16:
                raise g.UserError(f"the FLUX ControlNet's vae gives {latent.shape[1]}-channel latents; FLUX needs the 16-channel FLUX VAE")
            out[latent_key(c, w * 8, h * 8)] = pack(latent)
            ctx.log.info("control: hint of %s encoded by the VAE at %dx%d -> %d tokens", c.model.get("name", "ControlNet"), w * 8, h * 8,
                         out[latent_key(c, w * 8, h * 8)].shape[1])
    return out


class FluxControls(ControlsBase):
    """Block residual kwargs for FLUX transformer calls; `latents` holds the encoded hints of diffusers-layout controls."""

    families = FLUX_FAMILIES
    network = "FLUX transformer"

    def __init__(self, *args: Any, latents: dict[tuple, torch.Tensor] | None = None, **kw: Any):
        super().__init__(*args, **kw)
        self.latents = dict(latents or {})

    def _cond(self, c: Control, width: int, height: int) -> torch.Tensor:
        if c.family == FAMILY_XLABS:
            key = ("xlabs", ident(c.hint), c.resize, width, height)
            if key not in self._prepared:
                self._prepared[key] = self.pixel_hint(c, width, height) * 2.0 - 1.0
            return self._prepared[key]
        key = ("latent", *latent_key(c, width, height))
        if key not in self._prepared:
            if key[1:] not in self.latents:
                raise g.ModelLoadError(f"the hint of {c.model.get('name', 'ControlNet')} was not encoded for {width}x{height}")
            self._prepared[key] = self.latents[key[1:]].to(self.device, self.dtype_of(c))
            self.sizes.add((width, height))
        return self._prepared[key]

    def _forward(self, members: Group, rows: list[g.CondEntry], x_in: torch.Tensor, t: torch.Tensor, b: int):
        first = members[0][1]
        module, dt, dev = self.modules[first.model["key"]], self.dtype_of(first), self.device
        h, w = x_in.shape[-2:]
        sl = [slice(r * b, (r + 1) * b) for r, _ in members]
        x = pack(torch.cat([x_in[s] for s in sl])).to(dev, dt)
        t5 = torch.cat([expand_rows(rows[r].cross_attn, b) for r, _ in members]).to(dev, dt)
        pooled = torch.cat([expand_rows(rows[r].pooled, b) for r, _ in members]).to(dev, dt)
        guidance = None
        if module.config.guidance_embeds:
            guidance = torch.cat([torch.full((b,), float(rows[r].extras.get("guidance", DEFAULT_GUIDANCE)), device=dev) for r, _ in members])
        cond = torch.cat([hints.batch_rows(self._cond(first, w * 8, h * 8), b)] * len(members))
        mode = None
        if getattr(module, "union", False):
            if first.control_type is None:
                raise g.UserError("this FLUX union ControlNet needs a control_type")
            mode = torch.full((x.shape[0], 1), int(first.control_type), device=dev, dtype=torch.long)
        double, single = module(hidden_states=x, controlnet_cond=cond, controlnet_mode=mode, conditioning_scale=1.0,
                                encoder_hidden_states=t5, pooled_projections=pooled,
                                timestep=t.reshape(-1)[:1].expand(x.shape[0]).to(dev, dt), img_ids=image_ids(h, w).to(dev),
                                txt_ids=torch.zeros(t5.shape[1], 3, device=dev), guidance=guidance, return_dict=False)
        self.forwards += 1
        return sl, double, single

    def _scaled(self, res: torch.Tensor, members: Group, sl: list[slice], b: int, nb: int, hw: tuple[int, int]) -> torch.Tensor:
        """One residual `[len(members) * b, tokens, dim]` as a full-batch tensor with strength and mask applied."""
        dt = self.out_dtype or res.dtype
        masks = [self.mask_at(c, (hw[0] // 2, hw[1] // 2), hw) for _, c in members]
        if len(members) * b == nb and all(m is None for m in masks) and len({c.strength for _, c in members}) == 1:
            return res.to(dt) * members[0][1].strength
        acc = torch.zeros((nb, *res.shape[1:]), device=res.device, dtype=dt)
        for k, ((_, c), s, m) in enumerate(zip(members, sl, masks)):
            piece = res[k * b:(k + 1) * b].to(dt) * c.strength
            if m is not None:
                piece = piece * hints.batch_rows(m, b, "control mask").flatten(1).unsqueeze(-1).to(dt)
            acc[s] += piece
        return acc

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[g.CondEntry]) -> dict[str, Any]:
        """Transformer kwargs for `x_in` (`[len(rows) * B, 16, h, w]`) at model time `t` / `sigma`; empty when no
        control is active on any row."""
        nb, (h, w) = x_in.shape[0], x_in.shape[-2:]
        b = nb // len(rows)
        groups = self.groups(rows, sigma)
        if not groups:
            return {}
        double: list[torch.Tensor | None] = [None] * MAIN_DOUBLE
        single: list[torch.Tensor | None] = [None] * MAIN_SINGLE
        for members in groups:
            sl, d_out, s_out = self._forward(members, rows, x_in, t, b)
            family = members[0][1].family
            for slots, outs in ((double, d_out), (single, s_out)):
                if not outs:
                    continue
                scaled = [self._scaled(r, members, sl, b, nb, (h, w)) for r in outs]
                for i, j in enumerate(block_sources(len(scaled), len(slots), family)):
                    slots[i] = scaled[j] if slots[i] is None else slots[i] + scaled[j]
        out: dict[str, Any] = {REPEAT: False}
        for key, slots in ((DOUBLE, double), (SINGLE, single)):
            present = next((s for s in slots if s is not None), None)
            if present is None:
                continue
            zero = None
            if any(s is None for s in slots):
                zero = torch.zeros_like(present)
            out[key] = [zero if s is None else s for s in slots]
        return out

