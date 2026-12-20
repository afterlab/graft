"""Detect, SamSegment and SplitDetections."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit.images import compute_device, rgb_of
from graft_detect import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_detect import yolo
from graft_detect.detections import KIND, ORDERS, Detections
from graft_detect.safe_load import load_checkpoint
from graft_detect.sam_model import build_sam, refine

DET_TYPE = f"Opaque<{KIND}>"


def _model_key(prefix: str, ref: g.ModelFileRef, path: Path) -> str:
    return f"{prefix}:{ref.sha256 or path}"


def _wanted(labels: str, names: dict[int, str]) -> set[int] | None:
    """Class ids named by a comma separated filter (class names, case-insensitive, or ids); None means all."""
    tokens = [t.strip().lower() for t in labels.split(",") if t.strip()]
    if not tokens:
        return None
    by_name = {str(n).lower(): int(i) for i, n in names.items()}
    ids = set()
    for t in tokens:
        if t in by_name:
            ids.add(by_name[t])
        elif t.isdigit() and int(t) in names:
            ids.add(int(t))
        else:
            raise g.UserError(f"this detector has no class {t!r}; its classes are {sorted(by_name)}")
    return ids


@g.node(
    id="Detect",
    version="1.1",
    title="Detect objects (YOLO)",
    category="detail/detect",
    keywords=["UltralyticsDetectorProvider", "BboxDetectorSEGS", "bbox detector", "yolo", "object detection", "face detect", "detector"],
    description="Find objects with an ultralytics detector (box or segmentation model). Returns every instance above the "
                "score threshold as detections and the union of their masks (filled boxes for a box detector). "
                "`labels` keeps only the listed classes (comma separated names). A .pt file may hold weights and "
                "ultralytics network layers; one that holds anything else is refused.",
    inputs=[
        In("image", "Image"),
        In("model", "ModelFile<detector>", widget=g.w.model("detector")),
        In("threshold", "Float", default=0.5, min=0.0, max=1.0, step=0.01, widget=g.w.slider(), description="Lowest score kept, 0 to 1."),
        In("labels", "String", default="", description="Comma separated class names to keep; empty keeps all."),
        In("max_detections", "Int", default=20, min=1, max=300),
        g.residency_input(),
    ],
    outputs=[Out("detections", DET_TYPE), Out("mask", "Mask"), Out("labels", "List<String>", description="The class name of every instance, in the order of detections."),
             Out("scores", "List<Float>", description="The score of every instance, 0 to 1."),
             Out("boxes", "String", description="The boxes as x0,y0,x1,y1; ... in pixels, as the boxes input of SAM 3 segment takes them.")],
    device="gpu", models=["model"],
    cache="memory",
)
def detect(ctx: g.Context, *, image, model, threshold, labels, max_detections, residency: str = "auto") -> dict:
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"Detect takes a single image, got a batch of {frames.shape[0]}; convert the batch to a list and map over it")
    path = Path(ctx.resolve_model(model))
    entry = ctx.models.get(_model_key("graft.detect.yolo", model, path), arch="detector", label=model.name or path.name,
                           load=lambda: yolo.checkpoint_network(load_checkpoint(model, path)), residency=residency)
    device = compute_device(ctx)
    h, w = frames.shape[1:3]
    with ctx.models.use(entry, device=device):
        found = yolo.detect(entry.module, frames[0], threshold=threshold, max_det=max_detections, device=device)
    names: dict[int, str] = {int(k): str(v) for k, v in dict(entry.module.names).items()}
    wanted = _wanted(labels, names)
    keep = [i for i, c in enumerate(found.classes.tolist()) if wanted is None or c in wanted]
    masks = found.masks if found.masks is not None else yolo.box_masks(found.boxes, h, w)
    result = Detections(found.boxes, found.scores, found.classes, [names.get(int(c), str(int(c))) for c in found.classes], masks, w, h).select(keep)
    ctx.log.info("%s: %d instance(s) at threshold %.2f%s", model.name or path.name, len(result), threshold,
                 "" if wanted is None else f" (classes {sorted(names[i] for i in wanted)})")
    return {"detections": result, "mask": g.MaskValue(result.union_mask()), "labels": result.names, "scores": [float(s) for s in result.scores],
            "boxes": result.box_text()}


@g.node(
    id="SamSegment",
    version="1.0",
    title="SAM segment",
    category="detail/detect",
    keywords=["SAMDetector", "SAMLoader", "segment anything", "sam", "refine masks"],
    description="Refine detections with Segment Anything: every box (plus a point at its centre) becomes the prompt of one mask. Without a SAM file the "
                "detections pass through unchanged. `mask_threshold` is the logit above which a pixel belongs to the mask.",
    inputs=[
        In("image", "Image"),
        In("sam", "ModelFile<sam>", label="SAM", optional=True, widget=g.w.model("sam")),
        In("detections", DET_TYPE),
        In("mask_threshold", "Float", default=0.0, min=-10.0, max=10.0, step=0.1),
        g.residency_input(),
    ],
    outputs=[Out("detections", DET_TYPE), Out("mask", "Mask")],
    device="gpu", models=["sam"],
    cache="memory",
)
def sam_segment(ctx: g.Context, *, image, sam, detections, mask_threshold, residency: str = "auto") -> dict:
    frames = rgb_of(image)
    if frames.shape[0] != 1:
        raise g.UserError(f"SamSegment takes a single image, got a batch of {frames.shape[0]}")
    h, w = frames.shape[1:3]
    if (detections.width, detections.height) != (w, h):
        raise g.UserError(f"the detections were found in a {detections.width}x{detections.height} image but this one is {w}x{h}")
    if sam is None or len(detections) == 0:
        return {"detections": detections, "mask": g.MaskValue(detections.union_mask())}
    path = Path(ctx.resolve_model(sam))

    def load() -> torch.nn.Module:
        return build_sam(load_checkpoint(sam, path), sam.name or path.name)

    entry = ctx.models.get(_model_key("graft.detect.sam", sam, path), arch="sam", label=sam.name or path.name, load=load, residency=residency)
    device = compute_device(ctx)
    with ctx.models.use(entry, device=device):
        masks = refine(entry.module, frames[0], detections.boxes, mask_threshold)
    result = detections.with_masks(masks)
    ctx.log.info("SAM refined %d box(es)", len(result))
    return {"detections": result, "mask": g.MaskValue(result.union_mask())}


@g.node(
    id="SplitDetections",
    version="1.1",
    title="Split detections",
    category="mask",
    keywords=["SEGSToMaskList", "detections to masks", "split masks", "instances"],
    description="One mask per detected instance, as a list: ordered left to right, by area (largest first) or by score, "
                "keeping at most `limit` (0 keeps all). The list feeds per-item processing and counting.",
    inputs=[
        In("detections", DET_TYPE),
        In("order", "String", default="left_right", choices=list(ORDERS), choices_were={"left_to_right": "left_right", "confidence": "score"}),
        In("limit", "Int", default=0, min=0, max=300),
    ],
    outputs=[Out("masks", "List<Mask>")],
    device="cpu",
)
def split_detections(ctx: g.Context, *, detections, order, limit) -> dict:
    idx = detections.ordered(order)
    if limit > 0:
        idx = idx[:limit]
    instance = detections.instance_masks()
    return {"masks": [g.MaskValue(instance[i : i + 1].clone()) for i in idx]}
