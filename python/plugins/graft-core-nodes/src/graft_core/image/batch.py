"""ImageBatch and the explicit batch <-> list conversions."""

from __future__ import annotations

from dataclasses import replace

import graft as g
import torch
from graft import In, Out

from graft_core.image.scale import resize_image, resize_mask
from graft_core.image.tensors import rgb_of
from graft_core.latent.value import joined_index, one_part

CONVERTIBLE = ("Image", "Mask", "Latent<sdxl>", "Latent<flux1>")


def stack_images(items: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate batches; later images that differ in size are resized (bicubic) to the first one's."""
    first = items[0]
    h, w = first.shape[1:3]
    return torch.cat([t if t.shape[1:3] == (h, w) else resize_image(t, w, h, "bicubic") for t in items])


@g.node(
    id="ImageBatch",
    version="1.0",
    title="Image batch",
    category="image/batch",
    keywords=["ImageBatch", "batch images", "combine images"],
    description="Join images and batches into one batch, in input order. Images of another size are resized to the first.",
    inputs=[In("items", "Image", variadic=(1, None))],
    outputs=[Out("image", "Image")],
    device="cpu",
    comfy=g.comfy("ImageBatch", inputs={"image1": "items"}, outputs=["image"]),
)
def image_batch(ctx: g.Context, *, items) -> dict:
    return {"image": g.ImageValue(stack_images([rgb_of(v, f"items[{i}]") for i, v in enumerate(items)]))}


def _split(value):
    if isinstance(value, g.ImageValue):
        return [g.ImageValue(t.unsqueeze(0)) for t in value.tensor]
    if isinstance(value, g.MaskValue):
        return [g.MaskValue(t.unsqueeze(0)) for t in value.tensor]
    if isinstance(value, g.LatentValue):
        one_part(value, "Batch to list")
        mask = value.noise_mask
        return [replace(value, samples=value.samples[i : i + 1],
                        noise_mask=None if mask is None else mask[min(i, mask.shape[0] - 1) : min(i, mask.shape[0] - 1) + 1],
                        batch_index=None if value.batch_index is None else [value.batch_index[i]])
                for i in range(value.samples.shape[0])]
    raise g.UserError(f"cannot split a {type(value).__name__} into a list")


def _join(items: list):
    if not items:
        raise g.UserError("the list is empty; there is nothing to join into a batch")
    first = items[0]
    if isinstance(first, g.ImageValue):
        return g.ImageValue(stack_images([rgb_of(v) for v in items]))
    if isinstance(first, g.MaskValue):
        h, w = first.tensor.shape[1:]
        return g.MaskValue(torch.cat([m.tensor if m.tensor.shape[1:] == (h, w) else resize_mask(m.tensor, w, h) for m in items]))
    if isinstance(first, g.LatentValue):
        for v in items:
            one_part(v, "List to batch")
        if any(v.arch != first.arch or v.samples.shape[1:] != first.samples.shape[1:] for v in items):
            raise g.UserError("latents of different shapes or architectures cannot be joined into one batch")
        masks = [v.noise_mask for v in items]
        if any(m is not None for m in masks):
            raise g.Unsupported("latents with a noise mask cannot be joined into one batch")
        return replace(first, samples=torch.cat([v.samples for v in items]), batch_index=joined_index(items))
    raise g.UserError(f"cannot join {type(first).__name__} values into a batch")


@g.node(
    id="BatchToList",
    version="1.0",
    title="Batch to list",
    category="image/batch",
    keywords=["image batch to list", "unbatch", "split batch"],
    description="Turn a batch (images, masks or latents) into a list with one item per batch entry, so downstream "
                "nodes run once per entry.",
    type_params={"T": g.tvar(*CONVERTIBLE)},
    inputs=[In("batch", "T")],
    outputs=[Out("items", "List<T>")],
    device="cpu",
)
def batch_to_list(ctx: g.Context, *, batch) -> dict:
    return {"items": _split(batch)}


@g.node(
    id="ListToBatch",
    version="1.0",
    title="List to batch",
    category="image/batch",
    keywords=["image list to batch", "stack images", "merge list"],
    description="Join a list of images, masks or latents into one batch, in list order (sizes follow the first item).",
    type_params={"T": g.tvar(*CONVERTIBLE)},
    inputs=[In("items", "List<T>")],
    outputs=[Out("batch", "T")],
    device="cpu",
)
def list_to_batch(ctx: g.Context, *, items) -> dict:
    return {"batch": _join(items)}
