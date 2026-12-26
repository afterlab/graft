"""The Qwen-Image network call (NetworkAdapter): latents `[B, 16, h, w]` packed 2x2 into tokens, the flow time as the
timestep (the network scales it by 1000), the prediction unpacked back to `[B, 16, h, w]`.

Entries of different text lengths share a call padded and masked (`batch_tokens = "pad"`): masked keys leave the
other tokens' attention unchanged and the text positions start after the image's, so padding does not move them.
True CFG rescales per packed token (`token_patch` 2x2, the default). An odd latent side is padded circularly to
even and cropped back.

Edit (2509 / 2511): the entries' reference latents (seam SM3, `conditioning.references`; the edit text node or
Reference latent adds them) are packed the same way and appended after the target's tokens, each its own RoPE frame
(1, 2, 3 ...; `img_shapes` lists them after the target), and only the target's tokens of the prediction are kept
(diffusers `QwenImageEditPlusPipeline`). An entry without references (a plain negative prompt) borrows the first
referencing entry's, as the reference concatenates the same picture latents to both CFG sides.

Layered: the latent's batch rows are the frames of one picture (`[F, 16, h, w]`, F = layers + 1: the recomposed picture
and the layers), so the sampler's image path carries them; per entry the F frames become one sequence (frame-major
tokens, frame i at RoPE frame i), the reference is the input picture's latent (the condition frame, RoPE frame -1 by the
layer 3-D RoPE), and the call passes the layer embedding's index 0 (`additional_t_cond`); the prediction goes back
to the F rows (diffusers `QwenImageLayeredPipeline`).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from graft_core import patches
from graft_core.conditioning import references
from graft_core.families.qwen_image.network import pack, unpack
from graft_core.sampling.models import compute_dtype, context_of, taken
from graft_core.seamless.wrap import tiled_axes


def _even(x: torch.Tensor) -> torch.Tensor:
    """Odd latent sides padded circularly to even (the 2x2 packing)."""
    ph, pw = x.shape[-2] % 2, x.shape[-1] % 2
    return F.pad(x, (0, pw, 0, ph), mode="circular") if ph or pw else x


def entry_references(entries: list[Any]) -> list[list[torch.Tensor]]:
    """Each entry's reference latents; entries without any take the first referencing entry's."""
    refs = [[r.latent for r in references.of(e)] for e in entries]
    shared = next((r for r in refs if r), [])
    return [r or shared for r in refs]


def _reference_rows(per_entry: list[list[torch.Tensor]], b: int) -> list[torch.Tensor]:
    """Per reference, `[len(entries) * b, 16, h, w]` in entry order (each entry's latent broadcast to its b rows)."""
    counts = {len(r) for r in per_entry}
    if len(counts) > 1:
        raise ValueError(f"the entries of one Qwen-Image call carry different numbers of reference pictures ({sorted(counts)})")
    out = []
    for k in range(counts.pop() if counts else 0):
        lats = [r[k] if r[k].ndim == 4 else r[k][:, :, 0] for r in per_entry]
        if len({tuple(t.shape[1:]) for t in lats}) > 1:
            raise ValueError("reference picture %d has different sizes on the entries of one call" % (k + 1))
        out.append(torch.cat([t.expand(b, *t.shape[1:]) if t.shape[0] == 1 else t[:b] for t in lats]))
    return out


class QwenImageAdapter:
    batch_tokens = "pad"
    token_patch = (1, 2, 2)
    reads = ("controlnet_block_samples", "attention_kwargs")

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        self.tile = tiled_axes(descriptor)
        self.layered = bool(getattr(getattr(module, "net_config", None), "use_additional_t_cond", False))

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, h, w = x_in.shape[0], x_in.shape[-2], x_in.shape[-1]
        e = len(entries)
        b = nb // e
        dev, dt = self.device, self.dtype
        context, mask = context_of(entries, b, self.batch_tokens)
        context = context.to(dev, dt)
        if mask is not None:
            mask = mask.to(dev) > 0.5
            if bool(mask.all()):
                mask = None
        x = _even(x_in.to(dev, dt))
        hh, ww = x.shape[-2], x.shape[-1]
        refs = [_even(r.to(dev, dt)) for r in _reference_rows(entry_references(entries), b)]
        t = torch.as_tensor(t, device=dev).float()
        timestep = t.reshape(-1)[:1].expand(nb) if t.numel() == 1 else t.reshape(nb)
        extra = taken(extra, self.reads)
        frames, rows = 1, nb
        if self.layered:  # the b rows of an entry are the frames of one picture: one sequence per entry
            if len(refs) != 1:
                raise ValueError("Qwen-Image-Layered needs the input picture as its one reference (Qwen-Image-Layered input node)")
            frames, rows = b, e
            context = context[::b]
            mask = None if mask is None else mask[::b]
            timestep = timestep[::b]
            refs = [r[::b] for r in refs]
            extra["additional_t_cond"] = torch.zeros(e, dtype=torch.long, device=dev)
        target = pack(x)  # [nb, n, 64]
        n = target.shape[1]
        target = target.reshape(rows, frames * n, target.shape[-1])
        tokens = torch.cat([target, *(pack(r) for r in refs)], dim=1)
        one = [(1, hh // 2, ww // 2)] * frames + [(1, r.shape[-2] // 2, r.shape[-1] // 2) for r in refs]
        pctx = patches.PatchContext(t=t, entries=entries, extras={"latent_shape": (nb, x.shape[1], hh, ww)})
        if self.tile is not None:
            extra["tile"] = self.tile
        out = self.module(tokens, context, mask, timestep, [one] * rows, patch_ctx=pctx, **extra)[0][:, :frames * n].float()
        return unpack(out.reshape(nb, n, out.shape[-1]), hh, ww)[..., :h, :w]
