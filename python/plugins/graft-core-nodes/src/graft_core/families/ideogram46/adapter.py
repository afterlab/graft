"""The Ideogram 4.6 network call (NetworkAdapter): latents [B, 128, h, w] (the FLUX.2 pipeline's 2x2 packing, channel
c * 4 + 2 * row + column) as row-major tokens in Ideogram's (row, column, channel) order, the model time 1 - sigma (cast to
the compute dtype, as the pipeline does), the velocity back as the flow prediction (its negative) [B, 128, h, w].

References (`conditioning.references`, in order) are unpacked to the 32-channel latent and packed 4x4 into 512-wide tokens
(the pipeline's `_encode_reference_image`); their sizes and count are checked against what the model takes. Entries
with another text length or another reference layout (a positive with pictures, a negative without) run one at a time.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core import patches
from graft_core.conditioning import references
from graft_core.families.ideogram46 import config as C
from graft_core.families.ideogram46.text import text_of
from graft_core.sampling.models import compute_dtype, expand_batch, keywords, taken

P = C.PATCH


def pack(x: torch.Tensor) -> torch.Tensor:
    """`[B, 128, h, w]` (channel c * 4 + 2 * row + column) -> `[B, h * w, 128]` (feature (2 * row + column) * 32 + c)."""
    b, c, h, w = x.shape
    return x.reshape(b, c // (P * P), P * P, h, w).permute(0, 3, 4, 2, 1).reshape(b, h * w, c)


def unpack(tokens: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _, c = tokens.shape
    return tokens.reshape(b, h, w, P * P, c // (P * P)).permute(0, 4, 3, 1, 2).reshape(b, c, h, w)


def pack_reference(latent: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """A reference latent `[B, 128, h, w]` -> `[B, (h / 2) (w / 2), 512]` tokens of 4x4 patches of the 32-channel latent
    (feature (4 * row + column) * 32 + c) and its token grid."""
    b, c, h, w = latent.shape
    ae = c // (P * P)
    z = latent.reshape(b, ae, P, P, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, ae, h * P, w * P)
    r = C.REFERENCE_PATCH
    gh, gw = h * P // r, w * P // r
    tokens = z.reshape(b, ae, gh, r, gw, r).permute(0, 2, 4, 3, 5, 1).reshape(b, gh * gw, ae * r * r)
    return tokens, (gh, gw)


def check_output(h: int, w: int) -> None:
    problem = C.check_size(w * C.SPATIAL, h * C.SPATIAL, "The output")
    if problem:
        raise g.UserError(problem)


def check_references(shapes: list[tuple[int, int]]) -> None:
    total = 0
    for i, (h, w) in enumerate(shapes, start=1):
        if h % 2 or w % 2:
            raise g.UserError(f"reference {i} is {w * C.SPATIAL}x{h * C.SPATIAL} pixels: Ideogram 4.6 takes references whose sides "
                              f"are multiples of {C.REFERENCE_PIXELS} pixels (Fit Ideogram 4.6 reference sizes them)")
        problem = C.check_size(w * C.SPATIAL, h * C.SPATIAL, f"Reference {i}")
        if problem:
            raise g.UserError(problem)
        total += (h // 2) * (w // 2)
    if total > C.MAX_REFERENCE_TOKENS:
        raise g.UserError(f"{len(shapes)} reference(s) make {total} tokens; Ideogram 4.6 takes at most {C.MAX_REFERENCE_TOKENS} "
                          "(about 20 megapixels in all): use fewer or smaller references")


def layout(entry: Any) -> tuple:
    """What must match for entries to share a call: the text length and the references' sizes."""
    return (int(text_of(entry).shape[1]), tuple(tuple(r.latent.shape[-2:]) for r in references.of(entry)))


class Ideogram46Adapter:
    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        self.reads = keywords(module, "hidden", "context", "timestep", "grid", "references", "reference_grids", "patch_ctx")

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, c, h, w = x_in.shape
        b = nb // len(entries)
        if len(entries) > 1 and len({layout(e) for e in entries}) > 1:
            ts = t.reshape(-1)
            parts = []
            for i, e in enumerate(entries):
                rows = slice(i * b, (i + 1) * b)
                parts.append(self(x_in[rows], ts[rows] if ts.numel() == nb else t, [e], extra))
            return torch.cat(parts)
        check_output(h, w)
        dev, dt = self.device, self.dtype
        context = torch.cat([expand_batch(text_of(e), b) for e in entries]).to(dev, dt)
        refs = references.latents(entries, b)
        tokens, grids = None, []
        if refs:
            check_references([tuple(r.shape[-2:]) for r in refs])
            packed = [pack_reference(r.to(dev, torch.float32)) for r in refs]
            tokens = torch.cat([p[0] for p in packed], dim=1).to(dt)
            grids = [p[1] for p in packed]
        sigma = t.to(dev).float().reshape(-1)
        sigma = sigma[:1].expand(nb) if sigma.numel() == 1 else sigma.reshape(nb)
        timestep = (1.0 - sigma).to(dt)
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, c, h, w)})
        out = self.module(pack(x_in.to(dev, dt)), context, timestep, (h, w), tokens, grids, patch_ctx=pctx, **taken(extra, self.reads))
        return -unpack(out.float(), h, w)
