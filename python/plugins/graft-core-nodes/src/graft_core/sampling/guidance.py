"""The denoiser the samplers call: conditioning entries, CFG, CFG rescale.

- Entries of one side (positive or negative) are evaluated separately and averaged with their weights:
  `strength` (default 1) times their `mask` (resized to the latent) or `area` (`[x, y, width, height]`
  in pixels, a rectangle of weight 1 over the whole latent; the model always sees the whole latent).
- Entries whose tensors have the same shapes run as one batch (cond and uncond in one forward), at most
  `max_batch` entries per call. An adapter may batch different sequence lengths (`batch_tokens`): "repeat" (unmasked
  cross-attention, the SD UNets) repeats each entry's tokens to the least common multiple of the lengths when that is at
  most 4x the longest (repeated keys leave cross-attention unchanged); "pad" (LLM-encoded families) pads to the longest
  and the adapter masks the padding (`models.context_of`, the entries' `attention_mask` extras).
- The entries' `cross_attn` and `pooled` are moved to the device once per run (`device`), not at every call.
- `model_call` wrappers (sampler hooks, `run.py`): each wraps the network call, outermost first,
  `wrapper.model_call(call, x_in, t, sigma, rows, extra)` with `call(x_in, t, sigma, rows, extra)` the next one; the
  innermost asks the extensions' kwargs and calls the network, so a wrapper that skips the call skips them too.
- Per-token model time (`time_mask`, `[B, N]`, set by the inpaint path for adapters with `per_token_time`): the model
  time is multiplied by it, so kept tokens see t = 0.
- CFG mixes the x0 estimates, u + s * (c - u) (the x0 map is affine with the same coefficients for both
  sides, so this equals CFG on the raw prediction); `cfg == 1` or no negative runs one pass.
- Sampler extensions (`extensions.py`): before every network call each one's `kwargs(x_in, t, sigma, rows)` is asked
  and the merged result goes to the model as `extra`; without extensions the model is called exactly as before.
- CFG rescale (Lin et al. 2023) is computed in the model's native prediction space: the guided
  prediction is rescaled to the conditional prediction's standard deviation (per item) and blended by phi.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import graft as g
import torch
import torch.nn.functional as F

from graft_core.latent.masks import mask_for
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
    weight = torch.ones((1, 1, *like.shape[2:]), device=like.device)
    if mask is not None and like.ndim != 4:
        weight = weight * mask_for(mask, tuple(like.shape), like.device)
    elif mask is not None:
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


def _shape_key(entry: Any, tokens: str | None = None) -> tuple:
    """Entries with equal keys run in one call: equal shapes, or with `tokens` ("repeat" / "pad") any sequence length
    (a masked entry never repeats)."""
    pooled = None if entry.pooled is None else tuple(entry.pooled.shape[1:])
    shape = tuple(entry.cross_attn.shape[1:])
    masked = "attention_mask" in (entry.extras or {})
    if tokens == "pad":
        return (tokens, shape[1:]), pooled
    if tokens == "repeat" and not masked:
        return (tokens, shape[1:]), pooled
    return shape, pooled


def token_groups(entries: list[Any], tokens: str | None) -> list[list[int]]:
    """Indexes of the entries that may share a call, in first-use order (module docstring)."""
    groups: dict[tuple, list[int]] = {}
    for i, e in enumerate(entries):
        groups.setdefault(_shape_key(e, tokens), []).append(i)
    out: list[list[int]] = []
    for key, idx in groups.items():
        lengths = {int(entries[i].cross_attn.shape[1]) for i in idx}
        if key[0][0] == "repeat" and len(lengths) > 1 and math.lcm(*lengths) > 4 * max(lengths):
            exact: dict[int, list[int]] = {}
            for i in idx:
                exact.setdefault(int(entries[i].cross_attn.shape[1]), []).append(i)
            out += list(exact.values())
        else:
            out.append(idx)
    return out


def _uploaded(entry: Any, device: Any) -> Any:
    """The entry with its token and pooled tensors on `device` (the same extras object)."""
    cross = entry.cross_attn.to(device)
    pooled = None if entry.pooled is None else entry.pooled.to(device)
    if cross is entry.cross_attn and pooled is entry.pooled:
        return entry
    return g.CondEntry(cross_attn=cross, pooled=pooled, extras=entry.extras)


class Guided:
    """`denoise(x, sigma) -> x0` for a model, its sampling object and both conditioning sides."""

    def __init__(self, model: Model, ms: ModelSampling, positive: list[Any], negative: list[Any] | None, *,
                 cfg: float, rescale: float = 0.0, max_batch: int = 4, extensions: list[Any] | None = None,
                 wrappers: list[Any] | None = None, device: Any = None):
        self.model, self.ms = model, ms
        self.extensions = list(extensions or [])
        self.wrappers = list(wrappers or [])
        if device is not None:
            positive = [_uploaded(e, device) for e in positive]
            negative = None if negative is None else [_uploaded(e, device) for e in negative]
        self.sides = [positive] + ([negative] if negative and cfg != 1.0 else [])
        self.cfg, self.rescale, self.max_batch = float(cfg), float(rescale), max(1, int(max_batch))
        self.tokens = getattr(model, "batch_tokens", None)
        self.time_mask: torch.Tensor | None = None
        self.calls = 0

    def _network(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any], extra: Any) -> torch.Tensor:
        if self.extensions:
            extra = merge([e.kwargs(x_in, t, sigma, rows) for e in self.extensions] + ([extra] if extra else []))
        self.calls += 1
        return self.model(x_in, t, rows) if extra is None else self.model(x_in, t, rows, extra)

    def _call(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any]) -> torch.Tensor:
        call = self._network
        for w in reversed(self.wrappers):
            call = (lambda inner, hook: lambda *a: hook.model_call(inner, *a))(call, w)
        return call(x_in, t, sigma, rows, None)

    def _predict(self, x: torch.Tensor, sigma: torch.Tensor, entries: list[Any]) -> list[torch.Tensor]:
        """One prediction per entry, batching entries with equal tensor shapes."""
        c_in, t = self.ms.c_in(sigma), self.ms.model_time(sigma)
        if self.time_mask is not None:
            t = t * self.time_mask.to(t.device)
        out: list[torch.Tensor | None] = [None] * len(entries)
        for idx in token_groups(entries, self.tokens):
            for k in range(0, len(idx), self.max_batch):
                chunk = idx[k : k + self.max_batch]
                x_in = (x * c_in).repeat(len(chunk), *[1] * (x.ndim - 1))
                rows = [entries[i] for i in chunk]
                tk = t if t.ndim == 0 else t.repeat(len(chunk), *[1] * (t.ndim - 1))
                preds = self._call(x_in, tk, sigma, rows)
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
