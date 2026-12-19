"""Latent previews for nodes: the fast picture of a latent that the worker also sends while a sampler runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from graft.errors import Unsupported

if TYPE_CHECKING:
    from graft.values import ImageValue, LatentValue

_render: "Callable[[LatentValue], ImageValue] | None" = None


def provide(render: "Callable[[LatentValue], ImageValue]") -> None:
    """The worker's: `render` makes the pictures of `latent_rgb`."""
    global _render
    _render = render


def latent_rgb(latent: "LatentValue") -> "ImageValue":
    """An approximate picture of every batch item of an image or video latent (its first frame), one pixel per latent
    cell, without a VAE: through the preview map of the latent's architecture. Without a map it shows structure, not colour."""
    if _render is None:
        raise Unsupported("latent previews are made by the Graft worker, and this code runs outside it")
    return _render(latent)
