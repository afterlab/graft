"""The Wan network call (NetworkAdapter): latents `[B, C, T, h, w]`, the flow time as the timestep (x 1000), the umT5
states zero-padded to 512 tokens, and the I2V conditioning of the entries.

Entry extras the network reads (set by the Wan image-to-video node): `wan_concat` `[1, 20, T, h, w]` (a 4-channel frame
mask and the encoded conditioning frames, concatenated to the noisy latent for the 36-channel I2V / FLF2V networks) and
`wan_clip` `[n, 257, 1280]` (CLIP ViT-H penultimate tokens of the start picture, and of the end picture for FLF2V). An
entry without them uses the first entry's that has them (the reference conditions both CFG sides on the same images).
Wan 2.2 TI2V 5B takes its start picture as latent frame 0 and the model time per token (`per_token_time`: the sampler's
noise mask keeps frame 0 clean at t = 0, as the reference does). An odd latent side is padded (replicate) and cropped back.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core import patches
from graft_core.families.wan import config as C
from graft_core.sampling.models import compute_dtype

CONCAT_KEY = "wan_concat"
CLIP_KEY = "wan_clip"


def _first(entries: list[Any], key: str) -> torch.Tensor | None:
    return next((e.extras[key] for e in entries if key in (e.extras or {})), None)


def _per_entry(entries: list[Any], key: str, b: int, fallback: torch.Tensor | None) -> list[torch.Tensor]:
    out = []
    for e in entries:
        v = (e.extras or {}).get(key, fallback)
        v = torch.as_tensor(v)
        out.append(v.expand(b, *v.shape[1:]) if v.shape[0] == 1 else v)
    return out


class WanAdapter:
    batch_tokens = "pad"
    token_patch = C.PATCH

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        module.compute_dtype = self.dtype
        cfg = module.config
        self.per_token_time = cfg.model_type == "ti2v"
        self.concat = cfg.concat_channels
        self.clip = cfg.img_dim is not None
        self.reads = {*((CONCAT_KEY,) if self.concat else ()), *((CLIP_KEY,) if self.clip else ()), *getattr(module, "reads", ())}

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, c, frames, h, w = x_in.shape
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        length = max(C.TEXT_LEN, *(int(e.cross_attn.shape[-2]) for e in entries))
        context = torch.cat([_pad_text(e.cross_attn, b, length) for e in entries]).to(dev, dt)
        x = x_in.to(dev, torch.float32)
        if self.concat:
            first = _first(entries, CONCAT_KEY)
            if first is None:
                raise g.UserError("this Wan image-to-video model needs its start picture: wire Wan image to video into both prompts")
            y = torch.cat(_per_entry(entries, CONCAT_KEY, b, first)).to(dev, torch.float32)
            if tuple(y.shape[2:]) != (frames, h, w) or y.shape[1] != self.concat:
                raise g.UserError(f"the image conditioning is {tuple(y.shape[1:])}, the latent {tuple(x.shape[1:])} with "
                                  f"{self.concat} conditioning channels: use the latent of the same Wan image to video node")
            x = torch.cat([x, y], dim=1)
        clip = None
        if self.clip:
            first = _first(entries, CLIP_KEY)
            if first is None:
                raise g.UserError("this Wan 2.1 image-to-video model needs the CLIP vision features of its start picture: set the "
                                  "CLIP vision file on Wan image to video")
            clip = torch.cat(_per_entry(entries, CLIP_KEY, b, first)).to(dev, torch.float32)
            pos = self.module.config.img_pos
            if pos is not None and clip.shape[1] != pos:
                raise g.UserError(f"this Wan FLF2V model takes the CLIP features of a start and an end picture ({pos} tokens), got "
                                  f"{clip.shape[1]}: set end_image on Wan image to video")
        ph, pw = h % 2, w % 2
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph, 0, 0), mode="replicate")
        t = torch.as_tensor(t, device=dev).float()
        if t.ndim == 2:  # per token (TI2V 5B): the sampler's token mask is over the unpadded grid
            if ph or pw:
                t = F.pad(t.reshape(nb, frames, h // 2, w // 2), (0, pw, 0, ph), mode="replicate").reshape(nb, -1)
            timestep = t * C.NUM_TRAIN_TIMESTEPS
        else:
            timestep = (t.reshape(-1)[:1].expand(nb) if t.numel() == 1 else t.reshape(nb)) * C.NUM_TRAIN_TIMESTEPS
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": tuple(x.shape)})
        out = self.module(x, timestep, context, clip, patch_ctx=pctx)
        return out[..., :frames, :h, :w].float()


def _pad_text(states: torch.Tensor, b: int, length: int) -> torch.Tensor:
    s = states if states.ndim == 3 else states.unsqueeze(0)
    if s.shape[1] < length:
        s = F.pad(s, (0, 0, 0, length - s.shape[1]))
    return s.expand(b, *s.shape[1:]) if s.shape[0] == 1 else s
