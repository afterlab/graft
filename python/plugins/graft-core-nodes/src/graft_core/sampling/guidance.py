"""The denoiser the samplers call: conditioning entries, CFG, CFG rescale.

- Entries of one side (positive or negative) are evaluated separately and averaged with their weights:
  `strength` (default 1) times their `mask` (resized to the latent) or `area` (`[x, y, width, height]`
  in pixels, a rectangle of weight 1 over the whole latent; the model always sees the whole latent).
- Entries whose tensors have the same shapes run as one batch (cond and uncond in one forward), at most
  `max_batch` entries per call.
- CFG mixes the x0 estimates, u + s * (c - u) (the x0 map is affine with the same coefficients for both
  sides, so this equals CFG on the raw prediction); `cfg == 1` or no negative runs one pass.
- Sampler extensions (`extensions.py`): before every network call each one's `kwargs(x_in, t, sigma, rows)` is asked
  and the merged result goes to the model as `extra`; without extensions the model is called exactly as before.
- CFG rescale (Lin et al. 2023) is computed in the model's native prediction space: the guided
  prediction is rescaled to the conditional prediction's standard deviation (per item) and blended by phi.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F

from graft_core.sampling.extensions import merge
from graft_core.sampling.model_sampling import ModelSampling

Model = Callable[[torch.Tensor, torch.Tensor, list[Any]], torch.Tensor]


def _weight(entry: Any, like: torch.Tensor) -> torch.Tensor | float:
    """Per-pixel weight [B or 1, 1, h, w] of one entry, or a plain float when it covers everything."""
    extras = entry.extras or {}
    strength = float(extras.get("strength", 1.0))
    mask, area = extras.get("mask"), extras.get("area")
    if mask is None and area is None:
        return strength
    h, w = like.shape[-2:]
    weight = torch.ones((1, 1, h, w), device=like.device)
    if mask is not None:
        m = torch.as_tensor(mask, dtype=torch.float32, device=like.device)
        m = m.reshape(-1, 1, *m.shape[-2:])
        weight = weight * F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
    if area is not None:
        x0, y0, aw, ah = (int(v) // 8 for v in area)
        rect = torch.zeros_like(weight)
        rect[..., y0 : y0 + ah, x0 : x0 + aw] = 1.0
        weight = weight * rect
    return weight * strength


def combine(preds: list[torch.Tensor], entries: list[Any]) -> torch.Tensor:
    """Weighted average of one side's predictions (a single plain entry passes through unchanged)."""
    weights = [_weight(e, preds[0]) for e in entries]
    if len(preds) == 1 and isinstance(weights[0], float) and weights[0] == 1.0:
        return preds[0]
    num = sum(w * p for w, p in zip(weights, preds))
    den = sum(weights)
    return num / den.clamp_min(1e-8) if torch.is_tensor(den) else num / den


def _shape_key(entry: Any) -> tuple:
    pooled = None if entry.pooled is None else tuple(entry.pooled.shape[1:])
    return tuple(entry.cross_attn.shape[1:]), pooled


class Guided:
    """`denoise(x, sigma) -> x0` for a model, its sampling object and both conditioning sides."""

    def __init__(self, model: Model, ms: ModelSampling, positive: list[Any], negative: list[Any] | None, *,
                 cfg: float, rescale: float = 0.0, max_batch: int = 4, extensions: list[Any] | None = None):
        self.model, self.ms = model, ms
        self.extensions = list(extensions or [])
        self.sides = [positive] + ([negative] if negative and cfg != 1.0 else [])
        self.cfg, self.rescale, self.max_batch = float(cfg), float(rescale), max(1, int(max_batch))
        self.calls = 0

    def _predict(self, x: torch.Tensor, sigma: torch.Tensor, entries: list[Any]) -> list[torch.Tensor]:
        """One prediction per entry, batching entries with equal tensor shapes."""
        c_in, t = self.ms.c_in(sigma), self.ms.model_time(sigma)
        groups: dict[tuple, list[int]] = {}
        for i, e in enumerate(entries):
            groups.setdefault(_shape_key(e), []).append(i)
        out: list[torch.Tensor | None] = [None] * len(entries)
        for idx in groups.values():
            for k in range(0, len(idx), self.max_batch):
                chunk = idx[k : k + self.max_batch]
                x_in = (x * c_in).repeat(len(chunk), 1, 1, 1)
                rows = [entries[i] for i in chunk]
                if self.extensions:
                    extra = merge([e.kwargs(x_in, t, sigma, rows) for e in self.extensions])
                    preds = self.model(x_in, t, rows, extra)
                else:
                    preds = self.model(x_in, t, rows)
                self.calls += 1
                for i, p in zip(chunk, preds.chunk(len(chunk))):
                    out[i] = p
        return out  # type: ignore[return-value]

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        flat = [e for side in self.sides for e in side]
        preds = self._predict(x, sigma, flat)
        x0s, at = [], 0
        for side in self.sides:
            x0s.append(self.ms.to_x0(combine(preds[at : at + len(side)], side), x, sigma))
            at += len(side)
        if len(x0s) == 1:
            return x0s[0]
        cond, uncond = x0s
        guided = uncond + (cond - uncond) * self.cfg
        if self.rescale:
            guided = self._rescaled(guided, cond, x, sigma)
        return guided

    def _rescaled(self, guided: torch.Tensor, cond: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        p_guided, p_cond = self.ms.from_x0(guided, x, sigma), self.ms.from_x0(cond, x, sigma)
        dims = tuple(range(1, p_cond.ndim))
        ratio = p_cond.std(dim=dims, keepdim=True) / p_guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
        mixed = self.rescale * (p_guided * ratio) + (1.0 - self.rescale) * p_guided
        return self.ms.to_x0(mixed, x, sigma)
