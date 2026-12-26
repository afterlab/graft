"""The MiniMax H3-Image network call (NetworkAdapter): one packed sequence per conditioning entry.

`[text | reference rows | generated rows]` (diffusers `build_image_packed_sequence`): the entry's text states (with their
modality tags: an edit's vision-block rows are tagged image), then every reference latent of the entry
(`conditioning.references`, each at its own size, noised to t = 0.999 with a fixed seeded noise and held there), then the
latent being sampled, all patchified (1, 2, 2) row-major. RoPE positions: text row i at (i, 0, 0); every image is one frame
on the rotary clock after the text (references first, the generated image last), its (h, w) axes centred on the unit
interval over the square root of its latent area and scaled by 32, in float64 as released. The model time t (= sigma) goes
in as 1 - sigma; the sampler's `output_head` extra (the PDD head of this sigma, `SamplingDefaults.output_heads`) picks the
head. The network predicts the data-ward velocity (x0 = x + sigma v); Graft's flow convention is x0 = x - sigma v, so the
prediction is returned negated.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from graft_core import patches
from graft_core.conditioning import references
from graft_core.families.h3_image import config as C
from graft_core.families.minimax_dit.network import IMAGE_TAG, TEXT_TAG, Seamless
from graft_core.sampling.models import compute_dtype
from graft_core.seamless import wrap

TAGS_KEY = "token_tags"  # an entry's per-token modality tags (LongTensor [L]); absent: every token is text


def patchify(x: torch.Tensor) -> torch.Tensor:
    """[B, C, h, w] -> [B, (h/2)(w/2), C*4] rows, row-major, features (c, ph, pw)."""
    b, c, h, w = x.shape
    p = C.PATCH
    return x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // p) * (w // p), c * p * p)


def unpatchify(rows: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _, f = rows.shape
    p = C.PATCH
    c = f // (p * p)
    return rows.reshape(b, h // p, w // p, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def _axis(dim: int, sqrt_area: float) -> np.ndarray:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    return np.linspace(left, left + ratio, dim // C.PATCH, endpoint=False) * C.ROPE_SPATIAL_SCALE


def frame_grid(h: int, w: int) -> torch.Tensor:
    """(h, w) RoPE coordinates [h/2 * w/2, 2] of one latent frame of h x w (float64)."""
    sq = float(np.sqrt(h * w))
    hh, ww = np.meshgrid(_axis(h, sq), _axis(w, sq), indexing="ij")
    return torch.from_numpy(np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1))


def positions(text_len: int, grids: list[tuple[int, int]]) -> torch.Tensor:
    """[S, 3] float64 positions of [text | one frame per latent grid] (the last grid is the generated image)."""
    rows = [torch.zeros(text_len, 3, dtype=torch.float64)]
    rows[0][:, 0] = torch.arange(text_len, dtype=torch.float64)
    for i, (h, w) in enumerate(grids):
        g = frame_grid(h, w)
        p = torch.empty(g.shape[0], 3, dtype=torch.float64)
        p[:, 0] = float(text_len + i)
        p[:, 1:] = g
        rows.append(p)
    return torch.cat(rows)


def seamless(text_len: int, grids: list[tuple[int, int]], tile: tuple[bool, bool]) -> Seamless:
    """The generated picture (the last of the latent `grids`) tiles along x and y."""
    out, at = [], text_len
    for h, w in grids:
        out.append((at, h // C.PATCH, w // C.PATCH))
        at += out[-1][1] * out[-1][2]
    h, w = grids[-1]
    return Seamless(wrap.Grids(total=at, text=(0, text_len), grids=tuple(out), made=len(out) - 1, tile=tile),
                    C.PATCH * C.ROPE_SPATIAL_SCALE / float(np.sqrt(h * w)))


def even(latent: torch.Tensor) -> torch.Tensor:
    """A reference latent cropped (top left) to whole patches."""
    h, w = latent.shape[-2] // C.PATCH * C.PATCH, latent.shape[-1] // C.PATCH * C.PATCH
    return latent[..., :h, :w]


def reference_noise(latent: torch.Tensor, index: int) -> torch.Tensor:
    """The fixed noise a reference is noised with (seeded per reference position, the same at every step)."""
    gen = torch.Generator().manual_seed(1000 + index)
    return torch.randn(latent.shape, generator=gen, dtype=torch.float32)


class H3ImageAdapter:
    reads = ("output_head",)

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.module, self.device = module, device
        self.dtype = compute_dtype("flow", module, descriptor)
        module.compute_dtype = self.dtype
        self.tile = wrap.tiled_axes(descriptor)
        self._refs: dict[tuple, torch.Tensor] = {}

    def _reference_rows(self, refs: list[references.Reference], b: int) -> tuple[torch.Tensor | None, list[tuple[int, int]]]:
        if not refs:
            return None, []
        rows, grids = [], []
        for i, ref in enumerate(refs):
            lat = even(ref.latent.float())
            if lat.ndim != 4:
                raise ValueError(f"an H3-Image reference is an image latent [B, 24, h, w], got {tuple(lat.shape)}")
            key = (id(ref.latent), i, tuple(lat.shape))
            noised = self._refs.get(key)
            if noised is None:
                t = torch.tensor(C.REFERENCE_T, dtype=torch.float32)
                noised = t * lat[:1].cpu() + (1.0 - t) * reference_noise(lat[:1], i)
                self._refs[key] = noised
            rows.append(patchify(noised))
            grids.append((int(lat.shape[-2]), int(lat.shape[-1])))
        return torch.cat(rows, dim=1).expand(b, -1, -1), grids

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        nb, c, h, w = x_in.shape
        if h % C.PATCH or w % C.PATCH:
            raise ValueError(f"MiniMax H3-Image latents need even sides (images a multiple of 32 pixels), got {w * 16}x{h * 16}")
        b = nb // len(entries)
        head = int((extra or {}).get("output_head", 0))  # other extension kwargs: the network takes none
        sigma = float(t.reshape(-1)[0]) if torch.is_tensor(t) else float(t)
        dev = self.device
        outs = []
        for i, entry in enumerate(entries):
            x = x_in[i * b:(i + 1) * b]
            text = entry.cross_attn
            text = (text.expand(b, *text.shape[1:]) if text.shape[0] == 1 else text[:b]).to(dev, self.dtype)
            length = text.shape[1]
            tags = (entry.extras or {}).get(TAGS_KEY)
            text_tags = torch.full((length,), TEXT_TAG, dtype=torch.long) if tags is None else torch.as_tensor(tags, dtype=torch.long).reshape(-1)
            if text_tags.numel() != length:
                raise ValueError(f"the conditioning has {length} tokens but {text_tags.numel()} modality tags")
            ref_rows, grids = self._reference_rows(references.of(entry), b)
            target = patchify(x.float())
            rows = target if ref_rows is None else torch.cat([ref_rows.to(target), target], dim=1)
            n_ref = 0 if ref_rows is None else ref_rows.shape[1]
            n_out = target.shape[1]
            timestep = torch.tensor(1.0 - sigma, dtype=torch.float32)
            row_t = torch.full((length + n_ref + n_out,), float(timestep), dtype=torch.float32)
            if n_ref:
                row_t[length:length + n_ref] = C.REFERENCE_T
            uniq, index = torch.unique(row_t, sorted=True, return_inverse=True)
            tags_all = torch.cat([text_tags, torch.full((n_ref + n_out,), IMAGE_TAG, dtype=torch.long)])
            pos = positions(length, [*grids, (h, w)])
            pctx = patches.PatchContext(t=t, entries=[entry], extras={"latent_shape": (b, c, h, w), "output_head": head})
            more = {} if self.tile is None else {"seamless": seamless(length, [*grids, (h, w)], self.tile)}
            v = self.module(rows.to(dev), text, uniq.to(dev), index.to(dev), tags_all.to(dev), pos.to(dev), out_rows=n_out, head=head,
                            patch_ctx=pctx, **more)
            outs.append(-unpatchify(v.float(), h, w))
        return torch.cat(outs)
