"""FilterMasks: keep, order and limit a list of masks (from SAM, a detector or SAM 3) by area, label and score."""

from __future__ import annotations

from typing import Any

import graft as g
import torch
from graft import In, Out

from graft_core.image.tensors import mask_of

ORDERS = ("none", "area", "left_right", "top_bottom", "score")


def as_list(value: Any) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _names(text: str) -> set[str]:
    return {t.strip().lower() for t in text.split(",") if t.strip()}


def mask_stats(mask: torch.Tensor) -> tuple[float, float, float]:
    """(area as a fraction of the frame, centre x, centre y) of the pixels above 0.5 of a `[B, H, W]` mask, centres in
    0..1; an empty mask has zero area and its centre at 0.5."""
    m = mask.amax(dim=0) > 0.5
    h, w = m.shape
    n = int(m.sum())
    if n == 0:
        return 0.0, 0.5, 0.5
    ys, xs = torch.nonzero(m, as_tuple=True)
    return n / (h * w), float(xs.float().mean() + 0.5) / w, float(ys.float().mean() + 0.5) / h


def filter_masks(masks: list[torch.Tensor], labels: list[str] | None, scores: list[float] | None, *, min_area: float,
                 max_area: float, keep_labels: str, drop_labels: str, order: str, limit: int) -> list[int]:
    """Indices of the masks that stay, in output order."""
    keep, drop = _names(keep_labels), _names(drop_labels)
    if (keep or drop) and labels is None:
        raise g.UserError("keep_labels and drop_labels need the labels input")
    for what, seq in (("labels", labels), ("scores", scores)):
        if seq is not None and len(seq) != len(masks):
            raise g.UserError(f"{what} has {len(seq)} entries but there are {len(masks)} masks")
    if order == "score" and scores is None:
        raise g.UserError("order by score needs the scores input")
    stats = [mask_stats(m) for m in masks]
    idx = []
    for i, (area, _, _) in enumerate(stats):
        if area < min_area or area > max_area:
            continue
        if labels is not None:
            name = str(labels[i]).strip().lower()
            if (keep and name not in keep) or name in drop:
                continue
        idx.append(i)
    if order == "area":
        idx.sort(key=lambda i: -stats[i][0])
    elif order == "left_right":
        idx.sort(key=lambda i: stats[i][1])
    elif order == "top_bottom":
        idx.sort(key=lambda i: stats[i][2])
    elif order == "score":
        idx.sort(key=lambda i: -float(scores[i]))
    return idx[:limit] if limit > 0 else idx


@g.node(
    id="FilterMasks",
    version="1.0",
    title="Filter masks",
    category="mask",
    keywords=["filter segs", "SEGS filter", "sort masks", "keep largest", "mask list", "filter detections", "order masks"],
    description="Keep some of a list of masks and put them in order. `min_area` and `max_area` are fractions of the image "
                "(a mask's pixels above 0.5); with labels, `keep_labels` keeps only the listed names and `drop_labels` "
                "removes them (comma separated, case-insensitive). `order` sorts by area (largest first), left to right, "
                "top to bottom or by score (highest first); `limit` keeps the first N (0 keeps all). Labels and scores "
                "are filtered with the masks.",
    inputs=[
        In("masks", "List<Mask>"),
        In("labels", "List<String>", optional=True),
        In("scores", "List<Float>", optional=True),
        In("min_area", "Float", default=0.0, min=0.0, max=1.0, step=0.0005),
        In("max_area", "Float", default=1.0, min=0.0, max=1.0, step=0.0005),
        In("keep_labels", "String", default="", description="Comma separated labels to keep; empty keeps all."),
        In("drop_labels", "String", default="", description="Comma separated labels to remove."),
        In("order", "String", default="left_right", choices=list(ORDERS)),
        In("limit", "Int", default=0, min=0, max=1000),
    ],
    outputs=[Out("masks", "List<Mask>"), Out("labels", "List<String>"), Out("scores", "List<Float>"), Out("count", "Int")],
    device="cpu",
)
def filter_masks_node(ctx: g.Context, *, masks, labels, scores, min_area, max_area, keep_labels, drop_labels, order, limit) -> dict:
    items = as_list(masks)
    tensors = [mask_of(m, f"masks[{i}]") for i, m in enumerate(items)]
    lab = None if labels is None else [str(v) for v in as_list(labels)]
    sco = None if scores is None else [float(v) for v in as_list(scores)]
    idx = filter_masks(tensors, lab, sco, min_area=min_area, max_area=max_area, keep_labels=keep_labels,
                       drop_labels=drop_labels, order=order, limit=limit)
    ctx.log.info("kept %d of %d mask(s)", len(idx), len(items))
    return {"masks": [items[i] for i in idx], "labels": [] if lab is None else [lab[i] for i in idx],
            "scores": [] if sco is None else [sco[i] for i in idx], "count": len(idx)}
