"""Segment Anything with box prompts: build the network from a weights-only checkpoint and refine boxes into masks."""

from __future__ import annotations

from typing import Any

import leaxer as lx
import numpy as np
import torch

VARIANTS = {768: "vit_b", 1024: "vit_l", 1280: "vit_h"}


def build_sam(state: Any, name: str) -> torch.nn.Module:
    """The SAM network for a plain state dict; the variant (b, l, h) is read from the encoder width."""
    from segment_anything import sam_model_registry

    if not isinstance(state, dict) or "image_encoder.patch_embed.proj.weight" not in state:
        raise lx.ModelLoadError(f"{name} is not a Segment Anything checkpoint (no image encoder weights)")
    variant = VARIANTS.get(int(state["image_encoder.patch_embed.proj.weight"].shape[0]))
    if variant is None:
        raise lx.Unsupported(f"{name}: unknown SAM encoder width")
    net = sam_model_registry[variant](checkpoint=None)
    try:
        net.load_state_dict(state)
    except RuntimeError as exc:
        raise lx.ModelLoadError(f"{name} does not fit the {variant} network ({str(exc)[:160]})") from exc
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


@torch.inference_mode()
def refine(net: torch.nn.Module, image_rgb: torch.Tensor, boxes: torch.Tensor, mask_threshold: float) -> torch.Tensor:
    """Prompted masks: `image_rgb` `[H, W, 3]` 0..1, `boxes` `[N, 4]` xyxy pixels -> `[N, H, W]` bool, one mask per box (logits
    above `mask_threshold`). The prompt is the box plus a positive point at its centre: a box alone is ambiguous when
    it holds a face and hair, and the single mask then comes out patchy; the centre point settles it on the subject."""
    from segment_anything import SamPredictor

    h, w = image_rgb.shape[:2]
    predictor = SamPredictor(net)
    predictor.set_image((image_rgb.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy())
    out = []
    for box in boxes.tolist():
        x0, y0, x1, y1 = box
        logits, _scores, _low = predictor.predict(point_coords=np.asarray([[(x0 + x1) / 2, (y0 + y1) / 2]], dtype=np.float32),
                                                  point_labels=np.asarray([1]), box=np.asarray(box, dtype=np.float32),
                                                  multimask_output=False, return_logits=True)
        out.append(torch.from_numpy(logits[0] > mask_threshold))
    return torch.stack(out) if out else torch.zeros(0, h, w, dtype=torch.bool)
