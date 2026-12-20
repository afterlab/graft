"""The `graft.detect.detections` opaque value: the instances found in one image."""

from __future__ import annotations

from typing import Any

import graft as g
import torch

KIND = "graft.detect.detections"
ORDERS = ("left_right", "area", "score")  # the names of core FilterMasks


@g.opaque(KIND)
class Detections:
    """Boxes (xyxy pixels), scores, class ids and names, and optional per-instance masks, for one image of
    `width` x `height`. Masks are `[N, H, W]` uint8 (0 or 1). It crosses processes as named tensors plus JSON."""

    def __init__(self, boxes: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor, names: list[str],
                 masks: torch.Tensor | None, width: int, height: int):
        n = boxes.shape[0]
        if not (scores.shape[0] == classes.shape[0] == len(names) == n) or (masks is not None and masks.shape[0] != n):
            raise ValueError("detections: boxes, scores, classes, names and masks must have the same length")
        self.boxes, self.scores, self.classes, self.names = boxes.float(), scores.float(), classes.long(), list(names)
        self.masks = None if masks is None else masks.to(torch.uint8)
        self.width, self.height = int(width), int(height)

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    def select(self, indices: list[int]) -> "Detections":
        idx = torch.tensor(indices, dtype=torch.long)
        return Detections(self.boxes[idx], self.scores[idx], self.classes[idx], [self.names[i] for i in indices],
                          None if self.masks is None else self.masks[idx], self.width, self.height)

    def with_masks(self, masks: torch.Tensor) -> "Detections":
        return Detections(self.boxes, self.scores, self.classes, self.names, masks, self.width, self.height)

    def instance_masks(self) -> torch.Tensor:
        """`[N, H, W]` float masks; instances without a mask fall back to their filled box."""
        if self.masks is not None:
            return self.masks.float()
        m = torch.zeros(len(self), self.height, self.width)
        for i, (x0, y0, x1, y1) in enumerate(self.boxes.round().long().tolist()):
            m[i, max(y0, 0) : max(y1, 0), max(x0, 0) : max(x1, 0)] = 1.0
        return m

    def box_text(self) -> str:
        """The boxes as `x0,y0,x1,y1; ...` in pixels: the text a `boxes` input (SAM 3) reads."""
        return "; ".join(",".join(f"{v:.2f}" for v in box) for box in self.boxes.tolist())

    def union_mask(self) -> torch.Tensor:
        """`[1, H, W]` float: every instance together (all zero when nothing was found)."""
        if len(self) == 0:
            return torch.zeros(1, self.height, self.width)
        return self.instance_masks().amax(dim=0, keepdim=True)

    def ordered(self, order: str) -> list[int]:
        if order not in ORDERS:
            raise g.UserError(f"order must be one of {list(ORDERS)}, got {order!r}")
        idx = list(range(len(self)))
        if order == "left_right":
            return sorted(idx, key=lambda i: float(self.boxes[i, 0] + self.boxes[i, 2]))
        if order == "area":
            return sorted(idx, key=lambda i: -float((self.boxes[i, 2] - self.boxes[i, 0]) * (self.boxes[i, 3] - self.boxes[i, 1])))
        return sorted(idx, key=lambda i: -float(self.scores[i]))

    def to_bundle(self) -> tuple[dict[str, Any], dict[str, Any]]:
        tensors: dict[str, Any] = {"boxes": self.boxes, "scores": self.scores, "classes": self.classes}
        if self.masks is not None:
            tensors["masks"] = self.masks
        return tensors, {"names": self.names, "width": self.width, "height": self.height}

    @classmethod
    def from_bundle(cls, tensors: dict[str, Any], meta: dict[str, Any]) -> "Detections":
        return cls(tensors["boxes"], tensors["scores"], tensors["classes"], [str(n) for n in meta.get("names", [])],
                   tensors.get("masks"), int(meta["width"]), int(meta["height"]))
