"""The HunyuanVideo 1.5 network call (`FamilySpec.adapter`): one transformer forward on a batch of conditioning entries.

Latents are the VAE's model space `[B, 32, T, h, w]`. The transformer takes 65 channels: the noisy latent, the condition
latent and a one-channel mask. Text to video passes zeros for both; image to video (`HunyuanVideo15ImageToVideo`) puts
the encoded start image in the condition latent's first frame with mask 1 there (diffusers'
`prepare_cond_latents_and_mask`), and its SigLIP tokens join the text tokens. Each entry's text tokens are its valid
Qwen2.5-VL states (`cross_attn`), its byT5 glyph tokens `extras["glyph"]` and its image tokens `extras["vision"]`;
rows of different lengths are padded and masked. MeanFlow files (the step-distilled I2V release) also take the next
sigma of the schedule, `extra["timestep_r"]` (the sampler hook `family.MEANFLOW_HOOK`). The super-resolution files read
33 more channels, the upsampled low-resolution latent and its mask (`extras["sr_latent"]`, node
`HunyuanVideo15SuperResolution`; layout in `sr.condition`).
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.toolkit.sampling import PatchContext, expand_batch

from graft_hunyuan_video import sr

COND_KEY = "i2v_latent"  # [1, 32, 1, h, w] model-space latent of the start image
VISION_KEY = "vision"  # [1, 729, 1152] SigLIP last hidden state
GLYPH_KEY = "glyph"  # [1, Lg, 1472] byT5 states


def _pad(rows: list[torch.Tensor | None], width: int, dev, dt) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """[N, L_max, width] zero padded and its [N, L_max] bool mask; None when every row is empty."""
    lengths = [0 if r is None else int(r.shape[0]) for r in rows]
    top = max(lengths)
    if top == 0:
        return None, None
    out = torch.zeros(len(rows), top, width, device=dev, dtype=dt)
    mask = torch.zeros(len(rows), top, dtype=torch.bool, device=dev)
    for i, r in enumerate(rows):
        if r is not None and r.shape[0]:
            out[i, : r.shape[0]] = r.to(dev, dt)
            mask[i, : r.shape[0]] = True
    return out, mask


class HunyuanVideo15Adapter:
    """`(x_in [n * B, 32, T, h, w], t, entries, extra) -> velocity [n * B, 32, T, h, w]` in float32."""

    def __init__(self, network: torch.nn.Module, device: torch.device, *, dtype: torch.dtype = torch.bfloat16):
        self.network, self.device, self.dtype = network, device, dtype
        cfg = network.config
        self.text_width, self.glyph_width, self.vision_width = cfg.text_dim, cfg.byt5_dim, cfg.vision_dim
        self.cond_channels = cfg.out_channels
        self.sr = cfg.super_resolution
        self.meanflow = cfg.meanflow
        self.reads = (COND_KEY, VISION_KEY, *((sr.SR_KEY,) if self.sr else ()), *(("timestep_r",) if self.meanflow else ()))

    def _cond(self, entry: Any, b: int, shape: tuple[int, ...]) -> torch.Tensor:
        """The condition latent + mask `[b, C + 1, T, h, w]` of one entry (zeros for text to video)."""
        _, _, t, h, w = shape
        out = torch.zeros(b, self.cond_channels + 1, t, h, w)
        lat = (entry.extras or {}).get(COND_KEY)
        if lat is not None:
            lat = torch.as_tensor(lat).float()
            if lat.ndim == 4:
                lat = lat.unsqueeze(2)
            if lat.shape[1] != self.cond_channels or tuple(lat.shape[-2:]) != (h, w):
                raise g.UserError(f"the start image latent is {tuple(lat.shape)}, the video latent {tuple(shape)}: give Image to video "
                                  "the same width and height as the latent")
            out[:, : self.cond_channels, :1] = expand_batch(lat[:, :, :1], b)
            out[:, self.cond_channels, 0] = 1.0
        if not self.sr:
            return out
        low = (entry.extras or {}).get(sr.SR_KEY)
        if low is None:
            raise g.UserError("this is a HunyuanVideo 1.5 super-resolution model: condition it with Super-resolution (HunyuanVideo 1.5)")
        low = torch.as_tensor(low).float()
        if low.shape[1] != self.cond_channels or tuple(low.shape[2:]) != (t, h, w) or low.shape[0] not in (1, b):
            raise g.UserError(f"the low-resolution latent is {tuple(low.shape)}, the video latent {tuple(shape)}: use the latent "
                              "Super-resolution (HunyuanVideo 1.5) outputs")
        return sr.condition(out, expand_batch(low, b))

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        kw = dict(extra or {})
        nb = x_in.shape[0]
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        rows = [(e, j) for e in entries for j in range(b)]
        txt, txt_mask = _pad([_row(e.cross_attn, j) for e, j in rows], self.text_width, dev, dt)
        if txt is None or any(e.cross_attn.shape[-1] != self.text_width for e in entries):
            raise g.UserError(f"HunyuanVideo 1.5 takes {self.text_width}-wide text conditioning: encode the prompt with "
                              "Text encode (HunyuanVideo 1.5)")
        glyph, glyph_mask = _pad([_row((e.extras or {}).get(GLYPH_KEY), j) for e, j in rows], self.glyph_width, dev, dt)
        vis = [_row((e.extras or {}).get(VISION_KEY), j) for e, j in rows]
        vision = vision_mask = None
        if any(v is not None for v in vis):
            zeros = torch.zeros(next(v for v in vis if v is not None).shape)
            vision = torch.stack([(zeros if v is None else v.float()) for v in vis]).to(dev, dt)
            vision_mask = torch.tensor([v is not None for v in vis], device=dev)
        cond = torch.cat([self._cond(e, b, tuple(x_in.shape)) for e in entries])
        x = torch.cat([x_in.float(), cond.to(x_in.device)], dim=1)
        timestep = t.reshape(-1)[:1].expand(nb).to(dev).float()
        timestep_r = None
        if self.meanflow:
            r = kw.pop("timestep_r", None)
            timestep_r = torch.zeros(nb, device=dev) if r is None else torch.as_tensor(r, dtype=torch.float32).reshape(-1)[:1].expand(nb).to(dev)
        ctx = PatchContext(t=t, entries=entries, extras={"txt_tokens": int(txt.shape[1]), "extensions": kw})
        out = self.network(x.to(dev, dt), timestep, txt, txt_mask, byt5=glyph, byt5_mask=glyph_mask, vision=vision, vision_mask=vision_mask,
                           timestep_r=timestep_r, patch_ctx=ctx)
        return out.float()


def _row(value: Any, j: int) -> torch.Tensor | None:
    """Row `j` of a `[1 or B, L, D]` tensor (`[L, D]` as it is); None stays None."""
    if value is None:
        return None
    v = torch.as_tensor(value)
    if v.ndim == 2:
        return v
    return v[j] if v.shape[0] > 1 else v[0]
