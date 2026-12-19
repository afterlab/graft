"""The guidance methods: sampler hooks (from the model descriptor, `extensions.register_hook`) and extensions (from a
conditioning entry's extras, `extensions.register`), all through the sampler's guider hook (`guide(step)` after the CFG
mix, `sampling.guidance.GuideStep`), its network-call wrapper (`model_call`) and the attention call site (`site.py`).

Every method works on the x0 estimates the guider hook gives, or on the model's native prediction (`ms.from_x0`) where
the method is defined there; the x0 map is affine with the same coefficients for every pass of a step, so differences
and projections carry over exactly. Methods that change the CFG mix need a negative side (`step.uncond`); without one
(cfg 1, distilled models) they leave the step alone. Where a method re-mixes, it uses the model's CFG mode: standard
u + s (c - u) or cond_anchored c + s (c - u) (`mix`); true_cfg's per-token renorm, CFG normalization and CFG rescale of
the original mix are not applied again.

Hooks (descriptor `sampler_hooks` ids):

- `guider.apg` APG (Sadat et al. 2024, "Eliminating oversaturation and artifacts of high guidance scales"): the guidance
  difference with momentum (running sum, beta), its norm capped (per item), split into the parts parallel and orthogonal
  to the conditional x0; c + k (orthogonal + eta parallel).
- `guider.cfg_zero_star` CFG-Zero* (Fan et al. 2025): the unconditional prediction scaled by the least-squares factor
  <c, u> / |u|^2 (per item, native prediction), and the first `zero_init_steps` steps of the run with a zero prediction.
- `guider.tcfg` TCFG (Kwon et al. 2025, tangential damping): the unconditional prediction projected on the first right
  singular vector of [u; c] (per item), then the CFG mix.
- `guider.mahiro` Mahiro: the guided x0 pulled toward the "naive leap" s c by the cosine similarity of the signed square
  roots of s u and of the mean of s c and the guided x0 (similarity 1 keeps the guided x0, -1 gives s c).
- `guider.fresca` FreSca (Huang et al. 2025): the guidance difference scaled per spatial frequency, the centred square
  of half-width `freq_cutoff` by `scale_low`, the rest by `scale_high` (FFT over the last two dims).
- `guider.pag` PAG (Ahn et al. 2024, perturbed-attention guidance): one more conditional pass with the self-attention of
  the chosen layers replaced by identity (each token attends to itself); guided + scale (c - perturbed).
- `guider.slg` SLG (skip layer guidance, as in SD 3.5): within the [start, end] window of the schedule one more conditional
  pass without the chosen layers; guided + scale (c - skipped). A family whose network takes `extra["skip_layers"]`
  (its `SamplingDefaults.uncond_skip_layers` is set) skips whole layers; on the others the attention of those layers adds
  nothing (the call site's "skip").
- `guider.sag` SAG (Hong et al. 2023, self-attention guidance; UNets): the key saliency of the first mid-block
  self-attention of the unconditional pass (conditional without one) marks the salient latent cells (> 1); those cells of
  that side's x0 are Gaussian-blurred, the step's input moved by alpha (blurred - x0), one more pass of that side there;
  guided + scale (x0 - degraded prediction).
- `guider.freeu` FreeU (Si et al. 2024; UNets): the network's own FreeU (diffusers `enable_freeu`: backbone features of
  the first two up stages scaled by b1 / b2, their skip features' low frequencies by s1 / s2) for the run.

Extensions (conditioning extras):

- `nag` NAG (Chen et al. 2025, normalized attention guidance): each positive row carrying it gets a twin row in the same
  network call with the negative context (and the positive's pooled vector and extras). At every attention call the
  tokens whose queries are still equal in both rows (the latent tokens; all of them at a UNet's cross-attention) get
  `site.nag` of the two outputs in both rows, so the twin stays in lock-step. Works with cfg 1 (one pass) and with CFG.
- `perp_neg` Perp-Neg (Armandpour et al. 2023): one more pass with the empty prompt e; with p = c - e, n = u - e, the
  part of n orthogonal to p is subtracted: e + s (p - neg_scale (n - <n, p> / |p|^2 p)).
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.sampling import extensions
from graft_core.sampling.ext.guiders import site as S

NAG_KEY, PERP_NEG_KEY = "nag", "perp_neg"


def _mode(info: Any) -> str:
    from graft_core.sampling.guidance import GuidanceSpec

    try:
        return GuidanceSpec.of(info.model.descriptor, info.arch).mode
    except Exception:  # noqa: BLE001 - an unreadable block samples as standard CFG
        return "standard"


def mix(mode: str, cfg: float, cond: torch.Tensor, uncond: torch.Tensor) -> torch.Tensor:
    """The CFG mix of the model's mode: cond_anchored c + s (c - u), else u + s (c - u)."""
    return cond + (cond - uncond) * (cfg if mode == "cond_anchored" else cfg - 1.0)


def _dims(t: torch.Tensor) -> tuple[int, ...]:
    return tuple(range(1, t.ndim))


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=_dims(a), keepdim=True)


def _norm(t: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(t, dim=_dims(t), keepdim=True)


class _Hook:
    def __init__(self, info: Any, params: dict) -> None:
        self.info, self.params, self.mode = info, dict(params), _mode(info)

    def p(self, name: str, default: float) -> float:
        return float(self.params.get(name, default))


class APG(_Hook):
    def __init__(self, info, params):
        super().__init__(info, params)
        self.eta, self.threshold, self.momentum = self.p("eta", 1.0), self.p("norm_threshold", 5.0), self.p("momentum", -0.5)
        self.avg: torch.Tensor | None = None

    def guide(self, step):
        if step.uncond is None:
            return None
        cond = step.cond.float()
        diff = cond - step.uncond.float()
        if self.momentum:
            self.avg = diff if self.avg is None else diff + self.momentum * self.avg
            diff = self.avg
        if self.threshold > 0:
            diff = diff * (self.threshold / _norm(diff).clamp_min(1e-12)).clamp(max=1.0)
        unit = cond / _norm(cond).clamp_min(1e-12)
        parallel = _dot(diff, unit) * unit
        update = (diff - parallel) + parallel * self.eta
        k = step.cfg if self.mode == "cond_anchored" else step.cfg - 1.0
        return cond + update * k


class CFGZeroStar(_Hook):
    def __init__(self, info, params):
        super().__init__(info, params)
        n = int(self.params.get("zero_init_steps", 1))
        sigmas = info.sigmas
        self.zero_from = float(sigmas[min(n, len(sigmas) - 1) - 1]) if n > 0 and len(sigmas) > 1 else math.inf

    def guide(self, step):
        if step.uncond is None:
            return None
        ms, x, sigma = step.ms, step.x, step.sigma
        if float(sigma) >= self.zero_from * (1.0 - 1e-6):
            return ms.to_x0(torch.zeros_like(x), x, sigma)
        pc, pu = ms.from_x0(step.cond, x, sigma).float(), ms.from_x0(step.uncond, x, sigma).float()
        scaled = pu * (_dot(pc, pu) / (_dot(pu, pu) + 1e-8))
        if self.mode == "cond_anchored":
            pred = pc + (pc - scaled) * step.cfg
        else:
            pred = scaled + (pc - scaled) * step.cfg
        return ms.to_x0(pred, x, sigma)


def tangential(pu: torch.Tensor, pc: torch.Tensor) -> torch.Tensor:
    """`pu` projected on the first right singular vector of the per-item matrix [pu; pc] (TCFG)."""
    b = pu.shape[0]
    stacked = torch.stack([pu.reshape(b, -1), pc.reshape(b, -1)], dim=1).float()
    try:
        _, _, vh = torch.linalg.svd(stacked, full_matrices=False)
    except RuntimeError:
        _, _, vh = torch.linalg.svd(stacked.cpu(), full_matrices=False)
    v1 = vh[:, :1, :].to(stacked.device)
    flat = stacked[:, :1, :]
    return ((flat @ v1.transpose(-1, -2)) * v1).reshape(pu.shape)


class TCFG(_Hook):
    def guide(self, step):
        if step.uncond is None:
            return None
        ms, x, sigma = step.ms, step.x, step.sigma
        pc, pu = ms.from_x0(step.cond, x, sigma).float(), ms.from_x0(step.uncond, x, sigma).float()
        return mix(self.mode, step.cfg, step.cond, ms.to_x0(tangential(pu, pc), x, sigma))


def _signed_sqrt(t: torch.Tensor) -> torch.Tensor:
    return t.abs().sqrt() * t.sign()


class Mahiro(_Hook):
    def guide(self, step):
        if step.uncond is None:
            return None
        guided = step.guided.float()
        leap = step.cond.float() * step.cfg
        reference = _signed_sqrt(step.uncond.float() * step.cfg)
        merged = _signed_sqrt((leap + guided) / 2)
        sim = F.cosine_similarity(reference, merged, dim=1).mean()
        w = 2.0 * (sim + 1.0)  # [0, 4]
        return (guided * w + leap * (4.0 - w)) / 4.0


def frequency_scaled(t: torch.Tensor, low: float, high: float, cutoff: int) -> torch.Tensor:
    """`t` with its centred low frequencies (a square of half-width `cutoff` over the last two dims) scaled by `low`
    and the rest by `high` (FreSca)."""
    dims = (-2, -1)
    spec = torch.fft.fftshift(torch.fft.fftn(t.float(), dim=dims), dim=dims)
    h, w = t.shape[-2:]
    scale = torch.full((h, w), float(high), device=t.device)
    cy, cx, c = h // 2, w // 2, int(cutoff)
    scale[max(0, cy - c) : cy + c, max(0, cx - c) : cx + c] = float(low)
    spec = spec * scale
    return torch.fft.ifftn(torch.fft.ifftshift(spec, dim=dims), dim=dims).real.to(t.dtype)


class FreSca(_Hook):
    def guide(self, step):
        if step.uncond is None:
            return None
        diff = frequency_scaled(step.cond - step.uncond, self.p("scale_low", 1.0), self.p("scale_high", 1.25),
                                int(self.params.get("freq_cutoff", 20)))
        return mix(self.mode, step.cfg, step.uncond + diff, step.uncond)


class _SiteHook(_Hook):
    """A hook that uses the attention call site: installed with the network use, counts layers per network call."""

    def __init__(self, info, params):
        super().__init__(info, params)
        self.handles: list[Any] = []
        self.test = None

    def install(self):
        S.acquire()
        self.handles = S.watch_mid(self.info.network)
        self.test = S.layer_test(str(self.params.get("layers", "auto")), self.info.network)

    def restore(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        S.release()

    def model_call(self, call, x_in, t, sigma, rows, extra):
        with S.forward():
            return call(x_in, t, sigma, rows, extra)


class PAG(_SiteHook):
    def guide(self, step):
        scale = self.p("scale", 3.0)
        if scale == 0.0:
            return None
        with S.setting(perturb=("identity", self.test)):
            perturbed = step.predict(step.positive)
        return step.guided + (step.cond - perturbed) * scale


def takes_skip_layers(arch: str) -> bool:
    """The family's network reads `extra["skip_layers"]` (it declares unconditional skip layers)."""
    from graft_core.family.registry import find_family

    family = find_family(arch)
    return family is not None and bool(family.sampling(arch).uncond_skip_layers)


def layer_list(text: str) -> list[int]:
    try:
        out = [int(p) for p in str(text).replace(" ", "").split(",") if p]
    except ValueError as exc:
        raise g.UserError(f"layers: expected a comma list of integers, got {text!r}") from exc
    if not out:
        raise g.UserError("layers: give at least one layer")
    return out


class SLG(_SiteHook):
    def __init__(self, info, params):
        super().__init__(info, params)
        self.layers = layer_list(self.params.get("layers", "7,8,9"))
        self.native = takes_skip_layers(info.arch)
        self.top = float(info.ms.percent_to_sigma(self.p("start", 0.01)))
        self.bottom = float(info.ms.percent_to_sigma(self.p("end", 0.15)))

    def install(self):
        if not self.native:
            S.acquire()
            self.test = S.layer_test(",".join(str(i) for i in self.layers), self.info.network)

    def restore(self):
        if not self.native:
            S.release()

    def guide(self, step):
        scale = self.p("scale", 3.0)
        s = float(step.sigma)
        if scale == 0.0 or not (self.bottom < s <= self.top):
            return None
        if self.native:
            skipped = step.predict(step.positive, {"skip_layers": list(self.layers)})
        else:
            with S.setting(perturb=("skip", self.test)):
                skipped = step.predict(step.positive)
        return step.guided + (step.cond - skipped) * scale


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur over the last two dims, kernel of odd size about 6 sigma, reflected borders."""
    size = math.ceil(6 * sigma) + 1 - math.ceil(6 * sigma) % 2
    size = max(3, size)
    ax = torch.arange(size, dtype=torch.float32, device=x.device) - (size - 1) / 2
    k = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = k / k.sum()
    c = x.shape[1]
    pad = size // 2
    mode = "reflect" if pad < min(x.shape[-2:]) else "replicate"
    y = F.pad(x.float(), (pad, pad, pad, pad), mode=mode)
    y = F.conv2d(y, k.view(1, 1, 1, size).expand(c, 1, 1, size), groups=c)
    y = F.conv2d(y, k.view(1, 1, size, 1).expand(c, 1, size, 1), groups=c)
    return y.to(x.dtype)


class SAG(_SiteHook):
    def __init__(self, info, params):
        super().__init__(info, params)
        if getattr(info.network, "mid_block", None) is None:
            raise g.UserError(f"self-attention guidance needs a UNet model (SD 1.5, SDXL); a {info.arch} network has no mid block")
        self.maps: dict[int, torch.Tensor] = {}
        self.busy = False

    def install(self):
        S.acquire()
        self.handles = S.watch_mid(self.info.network)

    def model_call(self, call, x_in, t, sigma, rows, extra):
        if self.busy:
            with S.forward():
                return call(x_in, t, sigma, rows, extra)
        captured: dict[str, Any] = {}
        with S.forward(), S.setting(capture=captured):
            out = call(x_in, t, sigma, rows, extra)
        sal = captured.get("saliency")
        if sal is not None:
            b = x_in.shape[0] // max(1, len(rows))
            for r, row in enumerate(rows):
                self.maps[id(row)] = sal[r * b : (r + 1) * b]
        return out

    def guide(self, step):
        scale = self.p("scale", 0.5)
        x = step.x
        if scale == 0.0 or x.ndim != 4:
            return None
        side, x0 = (step.negative, step.uncond) if step.uncond is not None else (step.positive, step.cond)
        sal = self.maps.get(id(side[0]))
        if sal is None:
            return None
        hh, ww = x.shape[-2:]
        n = sal.shape[-1]
        f = math.sqrt(hh * ww / n)
        h, w = round(hh / f), round(ww / f)
        if h * w != n or sal.shape[0] != x.shape[0]:
            return None
        mask = F.interpolate((sal > 1.0).float().reshape(-1, 1, h, w), size=(hh, ww), mode="nearest").to(x0.dtype)
        degraded = gaussian_blur(x0, self.p("blur_sigma", 2.0)) * mask + x0 * (1.0 - mask)
        x_deg = x + step.ms.space.alpha(step.sigma) * (degraded - x0)
        self.busy = True
        try:
            pred = step.predict(side, None, x_deg)
        finally:
            self.busy = False
        return step.guided + (x0 - pred) * scale


class FreeU(_Hook):
    def __init__(self, info, params):
        super().__init__(info, params)
        if not hasattr(info.network, "enable_freeu"):
            raise g.UserError(f"FreeU works on UNet models (SD 1.5, SDXL); a {info.arch} network has no FreeU")

    def install(self):
        self.info.network.enable_freeu(s1=self.p("s1", 0.9), s2=self.p("s2", 0.2), b1=self.p("b1", 1.3), b2=self.p("b2", 1.4))

    def restore(self):
        self.info.network.disable_freeu()


class NAG:
    """Normalized attention guidance (module docstring); built for a run whose positive entries carry `nag`."""

    def __init__(self, info: Any) -> None:
        self.info, self.device = info, info.device
        self.twins: dict[int, Any] = {}
        self.calls = self.hits = 0
        self.warned = False

    def install(self):
        S.acquire()

    def restore(self):
        S.release()
        if self.calls and not self.hits and not self.warned:
            self.warned = True
            self.info.ctx.log.warning("NAG changed nothing: no attention call had the positive and negative rows in step "
                                      "(the network does not run them in one call)")

    def _twin(self, row: Any) -> Any:
        twin = self.twins.get(id(row.extras))
        if twin is None:
            spec = row.extras[NAG_KEY]
            extras = {k: v for k, v in row.extras.items() if k not in (NAG_KEY, "attention_mask")}
            if spec.get("attention_mask") is not None:
                extras["attention_mask"] = spec["attention_mask"]
            twin = g.CondEntry(cross_attn=spec["context"].to(self.device), pooled=row.pooled, extras=extras)
            self.twins[id(row.extras)] = twin
        return twin

    def model_call(self, call, x_in, t, sigma, rows, extra):
        tagged = [i for i, r in enumerate(rows) if NAG_KEY in (r.extras or {})]
        if not tagged:
            return call(x_in, t, sigma, rows, extra)
        n = len(rows)
        b = x_in.shape[0] // n

        def block(v: torch.Tensor, i: int) -> torch.Tensor:
            return v[i * b : (i + 1) * b]

        x2 = torch.cat([x_in, *(block(x_in, i) for i in tagged)])
        per_row = t.ndim > 0 and t.shape[0] == x_in.shape[0]
        t2 = torch.cat([t, *(block(t, i) for i in tagged)]) if per_row else t
        pairs = []
        for k, i in enumerate(tagged):
            spec = rows[i].extras[NAG_KEY]
            pairs.append((slice(i * b, (i + 1) * b), slice((n + k) * b, (n + k + 1) * b), float(spec["scale"]), float(spec["tau"]),
                          float(spec["alpha"])))
        s = S.site()
        before = s.nag_hits
        with S.setting(pairs=pairs):
            out = call(x2, t2, sigma, [*rows, *(self._twin(rows[i]) for i in tagged)], extra)
        self.calls += 1
        self.hits += s.nag_hits - before
        return out[: n * b]


class PerpNeg:
    """Perp-Neg (module docstring); built for a run whose positive entries carry `perp_neg`."""

    def __init__(self, info: Any) -> None:
        self.device = info.device
        self.empty: dict[int, Any] = {}

    def guide(self, step):
        if step.uncond is None:
            return None
        spec = next((e.extras[PERP_NEG_KEY] for e in step.positive if PERP_NEG_KEY in (e.extras or {})), None)
        if spec is None:
            return None
        entry = self.empty.get(id(spec))
        if entry is None:
            pooled = spec.get("pooled")
            entry = self.empty[id(spec)] = g.CondEntry(cross_attn=spec["cross_attn"].to(self.device),
                                                        pooled=None if pooled is None else pooled.to(self.device),
                                                        extras=dict(spec.get("extras") or {}))
        empty = step.predict([entry])
        pos, neg = step.cond - empty, step.uncond - empty
        perp = neg - pos * (_dot(neg, pos) / _dot(pos, pos).clamp_min(1e-12))
        return empty + (pos - perp * float(spec.get("neg_scale", 1.0))) * step.cfg


HOOKS = {"guider.apg": APG, "guider.cfg_zero_star": CFGZeroStar, "guider.tcfg": TCFG, "guider.mahiro": Mahiro,
         "guider.fresca": FreSca, "guider.pag": PAG, "guider.slg": SLG, "guider.sag": SAG, "guider.freeu": FreeU}


def register_all() -> None:
    for hook_id, cls in HOOKS.items():
        extensions.register_hook(hook_id, cls)
    extensions.register_extension(NAG_KEY, lambda info, rows: NAG(info))
    extensions.register_extension(PERP_NEG_KEY, lambda info, rows: PerpNeg(info))
