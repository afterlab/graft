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
- CFG modes (`GuidanceSpec`, from the descriptor's `sampling` block over the family's `SamplingDefaults`): `standard`
  u + s (c - u); `true_cfg` the same, then rescaled per token (channels x the adapter's `token_patch`) to the
  conditional prediction's norm (Qwen-Image); `cond_anchored` c + s (c - u) (Krea 2, Z-Image; s = 0 runs one pass);
  `none` one pass (distilled). `cfg_normalization` k > 0 caps the guided prediction's norm (per item) at k times the
  conditional one's; `cfg_truncation` p < 1 runs one pass once 1 - t > p (t = model time in [0, 1], flow: sigma);
  `uncond_skip_layers` runs the unconditional side on its own call with `extra["skip_layers"]` (MOSS); `output_heads`
  (descending sigmas) gives every call `extra["output_head"]` = the head of that sigma (H3-Image PDD). All are off by
  default, and off they leave the computation exactly as it was.
- Entry-combine hook: a hook or extension with `entry_weights(entries, like, sigma)` returns one weight per entry of a
  side (a float or a tensor broadcastable to the prediction), or None to leave the side to the next one; with none, the
  weights are the entries' own (`strength`, `mask`, `area` extras above; equal weights for plain entries).
  `CondEntry` fields beyond these extras are carried, never interpreted here.
- Guider hook: a hook or extension with `guide(step)` (`GuideStep`) may replace the guided x0 after the CFG mix (None
  keeps it); guiders run in order, each seeing the previous result in `step.guided`; `step.predict(entries, extra, x_in)` runs
  one more network pass (perturbed or extra conditioning; `x_in` a degraded input instead of the step's) and returns its
  combined x0.
- Experts (two-expert MoE models): `on_sigma(guided, sigma)`, set by the run, may swap `model` and `cfg` before a step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import graft as g
import torch
import torch.nn.functional as F

from graft_core.latent.masks import mask_for
from graft_core.sampling.extensions import merge
from graft_core.sampling.model_sampling import ModelSampling
from graft_core.sampling.space import FLOW

Model = Callable[[torch.Tensor, torch.Tensor, list[Any]], torch.Tensor]
CFG_MODES = ("standard", "true_cfg", "cond_anchored", "none")


@dataclass(frozen=True)
class GuidanceSpec:
    """How a model's CFG is mixed (module docstring); the defaults change nothing."""

    mode: str = "standard"
    normalization: float = 0.0
    truncation: float = 1.0
    skip_layers: tuple[int, ...] = ()
    output_heads: tuple[float, ...] | None = None
    experts: tuple[dict, ...] | None = None

    @classmethod
    def of(cls, descriptor: dict[str, Any], arch: str) -> GuidanceSpec:
        """The descriptor's `sampling` block over the family's `SamplingDefaults`."""
        from graft_core.family.registry import SamplingDefaults, find_family

        block = descriptor.get("sampling") or {}
        family = find_family(arch)
        d = family.sampling(arch) if family is not None else SamplingDefaults(kind="discrete")
        mode = str(block.get("cfg_mode", d.cfg_mode))
        if mode not in CFG_MODES:
            raise ValueError(f"unknown CFG mode {mode!r} (one of {', '.join(CFG_MODES)})")
        heads = block.get("output_heads", d.output_heads)
        experts = block.get("experts", d.experts)
        return cls(mode=mode, normalization=float(block.get("cfg_normalization", d.cfg_normalization) or 0.0),
                   truncation=float(block.get("cfg_truncation", d.cfg_truncation)),
                   skip_layers=tuple(int(i) for i in block.get("uncond_skip_layers", d.uncond_skip_layers) or ()),
                   output_heads=None if not heads else tuple(float(h) for h in heads),
                   experts=None if not experts else tuple(dict(e) for e in experts))


def time_fraction(ms: ModelSampling, sigma: torch.Tensor) -> float:
    """Model time in [0, 1] (1 = pure noise): sigma for flow models, the table position for discrete ones."""
    if ms.space is FLOW:
        return float(sigma)
    return float(ms.model_time(sigma)) / max(1, len(ms.table))


def output_head(heads: tuple[float, ...], sigma: float) -> int:
    """The head of `sigma`: the last i with heads[i] >= sigma, at most len(heads) - 2."""
    k = 0
    for i, h in enumerate(heads[:-1]):
        if h >= sigma - 1e-6:
            k = i
    return k


def token_norm(t: torch.Tensor, patch: tuple[int, ...] | None) -> tuple[torch.Tensor, torch.Tensor]:
    """`t` viewed as tokens (channels x patch cells) and the norm of each token (`[B, 1, n1, 1, n2, 1, ...]`)."""
    dims = tuple(t.shape[2:])
    patch = tuple(patch or ())[-len(dims):] if dims else ()
    patch = (1,) * (len(dims) - len(patch)) + patch
    if any(d % p for d, p in zip(dims, patch)):
        patch = (1,) * len(dims)
    shape = [t.shape[0], t.shape[1]]
    for d, p in zip(dims, patch):
        shape += [d // p, p]
    v = t.reshape(shape)
    return v, torch.linalg.vector_norm(v, dim=(1, *(3 + 2 * i for i in range(len(dims)))), keepdim=True)


@dataclass
class GuideStep:
    """What a guider sees at one step (module docstring); x0 estimates throughout."""

    x: torch.Tensor
    sigma: torch.Tensor
    cfg: float
    cond: torch.Tensor
    uncond: torch.Tensor | None
    guided: torch.Tensor
    ms: ModelSampling
    positive: list[Any]
    negative: list[Any] | None
    predict: Callable[..., torch.Tensor]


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


def combine(preds: list[torch.Tensor], entries: list[Any], weights: list[Any] | None = None) -> torch.Tensor:
    """Weighted average of one side's predictions (a single plain entry passes through unchanged); `weights` from an
    entry-combine hook replace the entries' own."""
    weights = [_weight(e, preds[0]) for e in entries] if weights is None else list(weights)
    if len(preds) == 1 and isinstance(weights[0], float) and weights[0] == 1.0:
        return preds[0]
    num = sum(w * p for w, p in zip(weights, preds))
    den = sum(weights)
    return num / den if isinstance(den, (int, float)) else num / den.clamp_min(1e-8)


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
                 wrappers: list[Any] | None = None, device: Any = None, guidance: GuidanceSpec | None = None,
                 combiners: list[Any] | None = None, guiders: list[Any] | None = None):
        self.model, self.ms = model, ms
        self.extensions = list(extensions or [])
        self.wrappers = list(wrappers or [])
        self.combiners = list(combiners or [])
        self.guiders = list(guiders or [])
        if device is not None:
            positive = [_uploaded(e, device) for e in positive]
            negative = None if negative is None else [_uploaded(e, device) for e in negative]
        self.positive, self.negative = positive, (negative or None)
        self.spec = guidance or GuidanceSpec()
        self.cfg, self.rescale, self.max_batch = float(cfg), float(rescale), max(1, int(max_batch))
        self.tokens = getattr(model, "batch_tokens", None)
        for hook in {id(h): h for h in (*self.wrappers, *self.combiners)}.values():
            if callable(getattr(hook, "bind_sides", None)):  # regional attention coupling: the adapter and both sides
                hook.bind_sides(model, self.positive, self.negative)
        self.time_mask: torch.Tensor | None = None
        self.on_sigma: Callable[[Guided, torch.Tensor], None] | None = None
        self.calls = 0

    @property
    def sides(self) -> list[list[Any]]:
        """The sides a step evaluates at the current cfg (truncation aside)."""
        return [self.positive] + ([self.negative] if self.negative is not None and not self._one_pass() else [])

    def _one_pass(self) -> bool:
        mode = self.spec.mode
        return mode == "none" or (self.cfg == 0.0 if mode == "cond_anchored" else self.cfg == 1.0)

    def _network(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any], extra: Any) -> torch.Tensor:
        if self.extensions:
            extra = merge([e.kwargs(x_in, t, sigma, rows) for e in self.extensions] + ([extra] if extra else []))
        self.calls += 1
        return self.model(x_in, t, rows) if extra is None else self.model(x_in, t, rows, extra)

    def _call(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any], extra: Any = None) -> torch.Tensor:
        call = self._network
        for w in reversed(self.wrappers):
            call = (lambda inner, hook: lambda *a: hook.model_call(inner, *a))(call, w)
        return call(x_in, t, sigma, rows, extra)

    def _predict(self, x: torch.Tensor, sigma: torch.Tensor, entries: list[Any], extra: dict | None = None) -> list[torch.Tensor]:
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
                preds = self._call(x_in, tk, sigma, rows, extra)
                for i, p in zip(chunk, preds.chunk(len(chunk))):
                    out[i] = p
                del preds, x_in
        return out  # type: ignore[return-value]

    def _combined(self, preds: list[torch.Tensor], side: list[Any], x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        weights = None
        if len(side) > 1:
            for c in self.combiners:
                weights = c.entry_weights(side, preds[0], sigma)
                if weights is not None:
                    break
        return self.ms.to_x0(combine(preds, side, weights), x, sigma)

    def predict(self, x: torch.Tensor, sigma: torch.Tensor, entries: list[Any], extra: dict | None = None) -> torch.Tensor:
        """The combined x0 of one side's entries (guiders' extra passes)."""
        return self._combined(self._predict(x, sigma, entries, extra), entries, x, sigma)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        if self.on_sigma is not None:
            self.on_sigma(self, sigma)
        spec = self.spec
        sides = self.sides
        if len(sides) == 2 and spec.truncation < 1.0 and 1.0 - time_fraction(self.ms, sigma) > spec.truncation:
            sides = sides[:1]
        extra = None if spec.output_heads is None else {"output_head": output_head(spec.output_heads, float(sigma))}
        if len(sides) == 2 and spec.skip_layers:
            skip = {**(extra or {}), "skip_layers": list(spec.skip_layers)}
            preds = self._predict(x, sigma, sides[0], extra) + self._predict(x, sigma, sides[1], skip)
        else:
            preds = self._predict(x, sigma, [e for side in sides for e in side], extra)
        x0s, at = [], 0
        for side in sides:
            x0s.append(self._combined(preds[at : at + len(side)], side, x, sigma))
            at += len(side)
        del preds
        if len(x0s) == 1:
            cond, uncond, guided = x0s[0], None, x0s[0]
        else:
            cond, uncond = x0s
            guided = self._mix(cond, uncond, x, sigma)
        if self.guiders:
            step = GuideStep(x=x, sigma=sigma, cfg=self.cfg, cond=cond, uncond=uncond, guided=guided, ms=self.ms,
                             positive=self.positive, negative=self.negative,
                             predict=lambda entries, extra=None, x_in=None: self.predict(x if x_in is None else x_in, sigma, entries,
                                                                                 extra))
            for guider in self.guiders:
                out = guider.guide(step)
                if out is not None:
                    step.guided = out
            guided = step.guided
        return guided

    def _mix(self, cond: torch.Tensor, uncond: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        spec = self.spec
        if spec.mode == "cond_anchored":
            guided = cond + (cond - uncond) * self.cfg
        else:
            guided = uncond + (cond - uncond) * self.cfg
        if spec.mode == "true_cfg":
            guided = self._token_renorm(guided, cond, x, sigma)
        if spec.normalization > 0.0:
            guided = self._capped(guided, cond, x, sigma)
        if self.rescale:
            guided = self._rescaled(guided, cond, x, sigma)
        return guided

    def _token_renorm(self, guided: torch.Tensor, cond: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Each token of the guided prediction rescaled to the conditional prediction's norm (Qwen-Image true CFG)."""
        patch = getattr(self.model, "token_patch", (1, 2, 2))
        p_guided, n_guided = token_norm(self.ms.from_x0(guided, x, sigma), patch)
        _, n_cond = token_norm(self.ms.from_x0(cond, x, sigma), patch)
        return self.ms.to_x0((p_guided * (n_cond / n_guided.clamp_min(1e-12))).reshape(guided.shape), x, sigma)

    def _capped(self, guided: torch.Tensor, cond: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """The guided prediction's norm (per item) capped at `normalization` times the conditional one's (Z-Image)."""
        p_guided, p_cond = self.ms.from_x0(guided, x, sigma), self.ms.from_x0(cond, x, sigma)
        dims = tuple(range(1, p_cond.ndim))
        top = torch.linalg.vector_norm(p_cond.float(), dim=dims, keepdim=True) * self.spec.normalization
        norm = torch.linalg.vector_norm(p_guided.float(), dim=dims, keepdim=True)
        scale = torch.where(norm > top, top / norm.clamp_min(1e-12), torch.ones_like(norm))
        return self.ms.to_x0(p_guided * scale, x, sigma)

    def _rescaled(self, guided: torch.Tensor, cond: torch.Tensor, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        p_guided, p_cond = self.ms.from_x0(guided, x, sigma), self.ms.from_x0(cond, x, sigma)
        dims = tuple(range(1, p_cond.ndim))
        ratio = p_cond.std(dim=dims, keepdim=True) / p_guided.std(dim=dims, keepdim=True).clamp_min(1e-8)
        mixed = self.rescale * (p_guided * ratio) + (1.0 - self.rescale) * p_guided
        return self.ms.to_x0(mixed, x, sigma)
