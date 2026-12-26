"""A VAE on a picture that wraps: the picture (or latent) is continued on each tiled side with what lies on the other one, the VAE
runs on that, and the middle is kept. What the VAE made of the continuation past the far edge is the near edge seen from the other
side; the two are blended over a few cells, so the edges join exactly even where the VAE looks farther than the continuation goes
(attention over the whole picture, a decoder that works in tiles)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from graft_core.seamless.wrap import tiled_axes

BORDER = 18  # latent cells continued on each side
FADE = 4  # latent cells the two views of an edge are blended over


def padded_shape(descriptor: dict[str, Any], shape: tuple[int, ...]) -> tuple[int, ...]:
    """The latent shape the VAE works on for a latent of `shape`."""
    tile = tiled_axes(descriptor)
    if tile is None:
        return tuple(shape)
    return (*shape[:-2], shape[-2] + 2 * BORDER * tile[1], shape[-1] + 2 * BORDER * tile[0])


def continued(x: torch.Tensor, tile: tuple[bool, bool], border: int) -> torch.Tensor:
    """`x` [..., H, W] with `border` cells of its other side added on both sides of every tiled axis."""
    for dim, on in ((-1, tile[0]), (-2, tile[1])):
        if on:
            n = x.shape[dim]
            x = x.index_select(dim, torch.arange(-border, n + border, device=x.device) % n)
    return x


def closed(x: torch.Tensor, tile: tuple[bool, bool], border: int, fade: int) -> torch.Tensor:
    """The middle of what a VAE made of a `continued` picture (`border` in its cells), its near edges blended with the far side's view."""
    for dim, on in ((-1, tile[0]), (-2, tile[1])):
        if not on:
            continue
        n = x.shape[dim] - 2 * border
        out = x.narrow(dim, border, n).clone()
        f = min(fade, n)
        weight = ((torch.arange(f, device=x.device, dtype=x.dtype) + 0.5) / f).reshape((-1, *(1,) * (-1 - dim)))
        near = out.narrow(dim, 0, f)
        near.copy_(near * weight + x.narrow(dim, border + n, f) * (1.0 - weight))
        x = out
    return x


def wrapping(entry: Any, descriptor: dict[str, Any]) -> Any:
    """The registered VAE `entry` with an `encode`, `decode` and `workspace` for a picture that wraps as the descriptor says."""
    tile = tiled_axes(descriptor)
    if tile is None:
        return entry

    def encode(module: Any, pixels: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        from graft_core.latent.size import DOWNSCALE, layout_of

        layout = layout_of(str(descriptor.get("arch") or ""))
        step = DOWNSCALE if layout is None else layout.spatial
        h, w = pixels.shape[-2] // step * step, pixels.shape[-1] // step * step
        return closed(entry.encode(module, continued(pixels[..., :h, :w], tile, BORDER * step), **kwargs), tile, BORDER, FADE)

    def decode(module: Any, samples: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        wide = continued(samples, tile, BORDER)
        out = entry.decode(module, wide, **kwargs)
        step = out.shape[-1] // wide.shape[-1]
        return closed(out, tile, BORDER * step, FADE * step)

    own = entry.workspace
    return replace(entry, encode=encode, decode=decode,
                   workspace=None if own is None else lambda shape, module: own(padded_shape(descriptor, shape), module))
