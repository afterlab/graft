"""A latent made from another one: what is not changed stays (sound, frame rate, masks, batch numbers). Nodes use these instead of
building a `LatentValue` field by field, which loses every field they do not name."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import graft as g
import torch

from graft_core.latent.masks import mask_for


def with_samples(latent: g.LatentValue, samples: torch.Tensor, **changes: Any) -> g.LatentValue:
    """`latent` with other `samples` (of a joint latent: of its main part, the other parts stay) and the fields in `changes`. A
    noise mask is resized with them, unless `noise_mask` is given; None removes it."""
    main = next(iter(latent.parts)) if latent.parts else None
    masks = dict(latent.part_masks or {})
    mask = changes.pop("noise_mask", "fit")
    if isinstance(mask, str):
        mask, masks[main] = _fitted(latent.noise_mask, samples), _fitted(masks.get(main), samples)
    else:
        masks[main] = mask if main in masks else None
    if main is not None:
        changes.setdefault("parts", {**latent.parts, main: samples})
        changes.setdefault("part_masks", {k: m for k, m in masks.items() if m is not None} or None)
    return replace(latent, samples=samples, noise_mask=mask, **changes)


def _fitted(mask: torch.Tensor | None, samples: torch.Tensor) -> torch.Tensor | None:
    if mask is None or mask.ndim != samples.ndim or mask.shape[2:] == samples.shape[2:]:
        return mask  # the sampler fits a mask of another rank
    return mask_for(mask, tuple(samples.shape))


def main_mask(latent: g.LatentValue) -> torch.Tensor | None:
    """The noise mask of `samples`: the latent's own, or the one a joint latent keeps for its main part."""
    if latent.noise_mask is not None or not latent.parts:
        return latent.noise_mask
    return (latent.part_masks or {}).get(next(iter(latent.parts)))


def one_part(latent: g.LatentValue, node: str) -> None:
    """Refuse a joint audio-video latent in a node that works on one tensor."""
    if latent.parts:
        raise g.UserError(f"{node} takes one latent, and this one holds {' and '.join(latent.parts)}: separate them with Split audio-video "
                          "latent, use this node on the part you mean, and put them together again with Join audio-video latent")


def joined_index(items: list[g.LatentValue]) -> list[int] | None:
    """The batch numbers of `items` in one batch (an item without any counts from 0); None when no item has them."""
    if all(i.batch_index is None for i in items):
        return None
    return [n for i in items for n in (i.batch_index if i.batch_index is not None else range(int(i.samples.shape[0])))]
