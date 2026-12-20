"""SAM 3 from transformers' `Sam3Model` (Apache-2.0), built on the meta device and filled from the file by Graft's loader.

Nothing is vendored. The detector takes a text prompt (a short noun phrase), exemplar boxes (positive or negative) or both,
and finds every matching instance in the picture with its mask. Clicked points are not a model input: they pick among the
instances the prompt found. Video tracking by detection (`Tracker`) links those instances from frame to frame by mask overlap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_detect.detections import Detections

SIDE = 1008  # the network's square input
TEXT_TOKENS = 32
TRACKER_PREFIXES = ("tracker_model.", "tracker_neck.")  # the video tracker of a full SAM 3 file; unused here
PROBE = "vision_encoder.backbone.embeddings.patch_embeddings.projection.weight"
FALLBACK_TEXT = "object"  # points alone give the detector nothing to look for; it finds objects and the points pick
VISUAL_TEXT = "visual"  # what the reference processor uses when the prompt is boxes only


def default_config() -> Any:
    from transformers import Sam3Config

    return Sam3Config()


def build_sam3(state: dict[str, torch.Tensor], name: str, *, device: torch.device, dtype: torch.dtype, config: Any = None) -> torch.nn.Module:
    """The detector for a SAM 3 / 3.1 state dict; a file that is not one is refused before anything is built."""
    from graft_core.toolkit.weights import LoadError, assign_weights, empty_module
    from transformers import Sam3Model

    probe = state.get(PROBE)
    if probe is None or "detr_decoder.query_embed.weight" not in state:
        raise g.ModelLoadError(f"{name} is not a SAM 3 file (no image encoder and DETR decoder weights)")
    if config is None:
        if tuple(probe.shape) != (1024, 3, 14, 14):
            raise g.Unsupported(f"{name}: unknown SAM 3 encoder size {tuple(probe.shape)}")
        config = default_config()
    net = empty_module(lambda: Sam3Model(config))
    try:
        assign_weights(net, state, device=device, dtype=dtype, ignore_unexpected=TRACKER_PREFIXES)
    except LoadError as exc:
        raise g.ModelLoadError(f"{name} does not fit the SAM 3 network: {str(exc)[:240]}") from exc
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


def parse_numbers(text: str, per_item: int, what: str) -> list[list[float]]:
    """`x0,y0,x1,y1; ...` (or one item per line) -> lists of `per_item` numbers."""
    items = []
    for chunk in text.replace("\n", ";").split(";"):
        chunk = chunk.strip().strip("[]()")
        if not chunk:
            continue
        try:
            nums = [float(v) for v in chunk.replace("[", "").replace("]", "").replace(" ", ",").split(",") if v.strip()]
        except ValueError as exc:
            raise g.UserError(f"{what}: {chunk!r} is not a list of numbers") from exc
        if len(nums) != per_item:
            raise g.UserError(f"{what}: each item needs {per_item} numbers, got {len(nums)} in {chunk!r}")
        items.append(nums)
    return items


def to_pixels(items: list[list[float]], w: int, h: int) -> list[list[float]]:
    """Coordinates in 0..1 are fractions of the picture; anything larger is pixels (decided over the whole list)."""
    if items and all(0.0 <= v <= 1.0 for it in items for v in it):
        return [[v * (w if i % 2 == 0 else h) for i, v in enumerate(it)] for it in items]
    return items


@dataclass
class Prompt:
    """What to look for: `text`, positive and negative exemplar `boxes` (xyxy pixels), and `points` that pick instances."""

    text: str = ""
    boxes: torch.Tensor | None = None  # [N, 4]
    negative_boxes: torch.Tensor | None = None  # [M, 4]
    points: list[tuple[float, float]] | None = None
    negative_points: list[tuple[float, float]] | None = None

    def empty(self) -> bool:
        return not (self.text.strip() or self.has_boxes() or self.points or self.negative_points)

    def has_boxes(self) -> bool:
        return (self.boxes is not None and len(self.boxes) > 0) or (self.negative_boxes is not None and len(self.negative_boxes) > 0)


class Sam3:
    """One loaded detector plus its tokenizer; `encode_text` is done once per prompt, `detect` once per picture."""

    def __init__(self, net: torch.nn.Module, tokenizer: Any):
        self.net, self.tok = net, tokenizer

    @property
    def dtype(self) -> torch.dtype:
        return next(self.net.parameters()).dtype

    @torch.inference_mode()
    def encode_text(self, prompt: Prompt, device: torch.device) -> tuple[Any, torch.Tensor]:
        text = prompt.text.strip() or (VISUAL_TEXT if prompt.has_boxes() else FALLBACK_TEXT)
        tokens = self.tok(text, padding="max_length", max_length=TEXT_TOKENS, truncation=True, return_tensors="pt")
        ids, mask = tokens["input_ids"].to(device), tokens["attention_mask"].to(device)
        return self.net.get_text_features(input_ids=ids, attention_mask=mask), mask

    @torch.inference_mode()
    def detect(self, image: torch.Tensor, prompt: Prompt, text: tuple[Any, torch.Tensor], *, threshold: float, max_instances: int,
               mask_threshold: float = 0.5, device: torch.device) -> Detections:
        """`image` `[H, W, 3]` 0..1 -> the instances above `threshold` (score x presence), best first, with full-size masks."""
        h, w = image.shape[:2]
        x = F.interpolate(image.permute(2, 0, 1)[None].to(device).float(), size=(SIDE, SIDE), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - 0.5) / 0.5).to(self.dtype)
        kw: dict[str, Any] = {}
        boxes = [b for b in (prompt.boxes, prompt.negative_boxes) if b is not None and len(b)]
        if boxes:
            xyxy = torch.cat(boxes).float()
            scale = torch.tensor([w, h, w, h], dtype=torch.float32)
            n = xyxy / scale
            cxcywh = torch.stack([(n[:, 0] + n[:, 2]) / 2, (n[:, 1] + n[:, 3]) / 2, n[:, 2] - n[:, 0], n[:, 3] - n[:, 1]], dim=1).clamp(0, 1)
            labels = torch.cat([torch.ones(0 if prompt.boxes is None else len(prompt.boxes)),
                                torch.zeros(0 if prompt.negative_boxes is None else len(prompt.negative_boxes))]).long()
            kw["input_boxes"] = cxcywh[None].to(device=device, dtype=self.dtype)
            kw["input_boxes_labels"] = labels[None].to(device)
        embeds, attention = text
        out = self.net(pixel_values=x, text_embeds=embeds, attention_mask=attention, **kw)
        scores = out.pred_logits[0].float().sigmoid()
        if out.presence_logits is not None:
            scores = scores * out.presence_logits[0].float().sigmoid().reshape(-1)[0]
        keep = (scores > threshold).nonzero().flatten()
        keep = keep[scores[keep].argsort(descending=True)][: max(1, max_instances)]
        if keep.numel() == 0:
            return empty_detections(w, h)
        logits = out.pred_masks[0, keep].float()[None]
        masks = (F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)[0].sigmoid() > mask_threshold).cpu()
        xyxy = out.pred_boxes[0, keep].float().cpu() * torch.tensor([w, h, w, h], dtype=torch.float32)
        result = Detections(xyxy, scores[keep].cpu(), torch.zeros(len(keep), dtype=torch.long),
                            [prompt.text.strip() or "object"] * len(keep), masks, w, h)
        return pick_by_points(result, prompt)


def empty_detections(w: int, h: int) -> Detections:
    return Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long), [], torch.zeros(0, h, w, dtype=torch.uint8), w, h)


def pick_by_points(found: Detections, prompt: Prompt) -> Detections:
    """Positive points keep the instances whose mask holds one of them; a negative point drops the instances it lands on."""
    if len(found) == 0 or not (prompt.points or prompt.negative_points):
        return found
    masks = found.instance_masks() > 0.5

    def hit(i: int, pts: list[tuple[float, float]]) -> bool:
        return any(0 <= int(y) < found.height and 0 <= int(x) < found.width and bool(masks[i, int(y), int(x)]) for x, y in pts)

    keep = [i for i in range(len(found)) if (not prompt.points or hit(i, prompt.points)) and not (prompt.negative_points and hit(i, prompt.negative_points))]
    return found.select(keep)


def mask_iou(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a > 0.5, b > 0.5
    union = (a | b).sum().item()
    return 0.0 if union == 0 else float((a & b).sum().item() / union)


def box_of(mask: torch.Tensor) -> list[float]:
    """The tight xyxy box of a `[H, W]` mask (all zeros when it is empty)."""
    ys, xs = (mask > 0.5).nonzero(as_tuple=True)
    if ys.numel() == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


class Tracker:
    """Tracking by detection: the objects of the prompt frame are followed by running the detector on every other frame
    (the same text, or the object boxes as exemplars when there is none) and matching each track to the detection that overlaps
    its last mask most. A track with no match on a frame has an empty mask there and keeps its last mask for the next match."""

    MIN_IOU = 0.1

    def __init__(self, sam: Sam3, prompt: Prompt, *, threshold: float, max_instances: int, device: torch.device):
        self.sam, self.prompt, self.threshold, self.max, self.device = sam, prompt, threshold, max_instances, device
        self.text = sam.encode_text(prompt, device)
        self.last: list[torch.Tensor] = []
        self.scores: list[float] = []

    def start(self, found: Detections) -> Detections:
        self.last = [m.clone() for m in found.instance_masks()]
        self.scores = found.scores.tolist()
        return self._result(found, list(range(len(found))), found.width, found.height)

    def step(self, frame: torch.Tensor) -> Detections:
        h, w = frame.shape[:2]
        if not self.last:
            return empty_detections(w, h)
        probe = Prompt(self.prompt.text, boxes=self.prompt.boxes if self.prompt.text.strip() else None)
        if not probe.text.strip():
            probe.boxes = torch.tensor([box_of(m) for m in self.last if m.any()], dtype=torch.float32)
            text = self.sam.encode_text(probe, self.device)
        else:
            text = self.text
        det = self.sam.detect(frame, probe, text, threshold=self.threshold, max_instances=self.max, device=self.device)
        cand = det.instance_masks()
        pairs = sorted(((mask_iou(self.last[t], cand[c]), t, c) for t in range(len(self.last)) for c in range(len(det))), reverse=True)
        used_t: set[int] = set()
        used_c: set[int] = set()
        match: dict[int, int] = {}
        for iou, t, c in pairs:
            if iou < self.MIN_IOU:
                break
            if t not in used_t and c not in used_c:
                match[t] = c
                used_t.add(t)
                used_c.add(c)
        tracks = sorted(match)
        for t, c in match.items():
            self.last[t] = cand[c].clone()
            self.scores[t] = float(det.scores[c])
        found = det.select([match[t] for t in tracks])
        return self._result(found, tracks, w, h)

    def _result(self, found: Detections, tracks: list[int], w: int, h: int) -> Detections:
        """Detections whose `classes` are the track numbers (stable across frames); lost tracks are simply absent."""
        if len(found) == 0:
            return empty_detections(w, h)
        return Detections(found.boxes, found.scores, torch.tensor(tracks, dtype=torch.long), [f"track {t}" for t in tracks], found.masks, w, h)
