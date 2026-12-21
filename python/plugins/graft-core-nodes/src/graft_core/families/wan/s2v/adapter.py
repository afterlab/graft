"""The network call of Wan S2V: latents `[B, 16, T, h, w]`, the flow time as the timestep (x 1000), the umT5 states
zero-padded to 512 tokens, and the S2V inputs every conditioning entry carries (`extras["wan_s2v"]`, set by Wan sound to
video: the reference and motion latents, the pose latents and the clip's audio features; the negative side has zero
audio, as the reference's unconditional pass)."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core import patches
from graft_core.families.wan import config as C
from graft_core.families.wan.adapter import _pad_text
from graft_core.sampling.models import compute_dtype

KEY = "wan_s2v"
TENSORS = ("ref", "motion", "cond", "audio")


def rows(entries: list[Any], key: str, b: int, names: tuple[str, ...], device: torch.device, what: str) -> dict[str, Any]:
    """The per-entry extras dict `key` of every entry, each tensor repeated to the entry's `b` batch rows and stacked
    in entry order (the order the denoiser batches `x_in` in)."""
    found = [(e.extras or {}).get(key) for e in entries]
    if any(v is None for v in found):
        raise g.UserError(f"this model needs {what} on both prompts (its conditioning node's positive and negative outputs)")
    out: dict[str, Any] = {k: v for k, v in found[0].items() if k not in names}
    for name in names:
        parts = [v.get(name) for v in found]
        if all(p is None for p in parts):
            out[name] = None
            continue
        if any(p is None for p in parts):
            raise g.UserError(f"the two prompts carry different {what}: wire both from the same conditioning node")
        out[name] = torch.cat([p.expand(b, *p.shape[1:]) if p.shape[0] == 1 else p for p in parts]).to(device, torch.float32)
    return out


class S2VAdapter:
    batch_tokens = "pad"
    reads = (KEY,)
    token_patch = C.PATCH

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        module.compute_dtype = self.dtype

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, _c, _frames, h, w = x_in.shape
        if h % 2 or w % 2:
            raise g.UserError("Wan S2V needs sides that are multiples of 16 pixels")
        b = nb // len(entries)
        dev, dt = self.device, self.dtype
        length = max(C.TEXT_LEN, *(int(e.cross_attn.shape[-2]) for e in entries))
        context = torch.cat([_pad_text(e.cross_attn, b, length) for e in entries]).to(dev, dt)
        s2v = rows(entries, KEY, b, TENSORS, dev, "the Wan sound to video inputs")
        t = torch.as_tensor(t, device=dev).float()
        timestep = (t.reshape(-1)[:1].expand(nb) if t.numel() == 1 else t.reshape(nb)) * C.NUM_TRAIN_TIMESTEPS
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": tuple(x_in.shape)})
        return self.module(x_in.to(dev, torch.float32), timestep, context, s2v=s2v, patch_ctx=pctx).float()
