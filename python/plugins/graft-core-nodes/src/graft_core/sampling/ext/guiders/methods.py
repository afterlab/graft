"""The guidance methods: sampler hooks (from the model descriptor, `extensions.register_hook`) and extensions (from a
conditioning entry's extras, `register_extension`), all through the sampler's guider hook (`guide(step)` after the CFG
mix, `sampling.guidance.GuideStep`), its network-call wrapper (`model_call`) and the attention call site (`site.py`).

Every method works on the x0 estimates of the step, or on the model's native prediction (`ms.from_x0`) where the method is
defined there; the x0 map is affine with the same coefficients for every pass of a step, so differences and projections carry
over exactly. APG, CFG-Zero*, TCFG, FreSca and Perp-Neg replace the CFG formula (`mix`): one of them acts in a run, CFG rescale and the
methods that add to the result (`guide`: Mahiro, PAG, SLG, SAG) come after it. They need a negative side (`step.uncond`); without one
(CFG 1, distilled models) they leave the step alone and the run names them. They use the model's CFG mode, standard u + s (c - u) or
cond_anchored c + s (c - u) (`mix`), without true_cfg's per-token renorm and CFG normalization; Perp-Neg goes through the model's
whole formula. On a joint audio-video latent they run part by part (`GuideStep.each`).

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
- `perp_neg` Perp-Neg (Armandpour et al. 2023): one more pass with the empty prompt e, run as the negative side runs; with p = c - e,
  n = u - e, the part of n orthogonal to p is taken off the difference of the model's formula over c and e; for standard CFG that is
  e + s (p - neg_scale (n - <n, p> / |p|^2 p)).
"""

from __future__ import annotations

import math
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from graft.memory import is_out_of_memory

from graft_core.sampling import extensions
from graft_core.sampling.ext.guiders import site as S
from graft_core.sampling.state import PartState, main_of, part_of, rows_of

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


class _Formula(_Hook):
    """A method that replaces the CFG formula: `remix(step, part)` on one tensor with both sides, once per part of a joint latent."""

    def mix(self, step):
        return None if step.uncond is None else step.each(self.remix)


class APG(_Formula):
    def __init__(self, info, params):
        super().__init__(info, params)
        self.eta, self.threshold, self.momentum = self.p("eta", 1.0), self.p("norm_threshold", 5.0), self.p("momentum", -0.5)
        self.avg: dict[str, torch.Tensor] = {}

    def remix(self, step, part):
        cond = step.cond.float()
        diff = cond - step.uncond.float()
        if self.momentum:
            diff = self.avg[part] = diff if part not in self.avg else diff + self.momentum * self.avg[part]
        if self.threshold > 0:
            diff = diff * (self.threshold / _norm(diff).clamp_min(1e-12)).clamp(max=1.0)
        unit = cond / _norm(cond).clamp_min(1e-12)
        parallel = _dot(diff, unit) * unit
        update = (diff - parallel) + parallel * self.eta
        k = step.cfg if self.mode == "cond_anchored" else step.cfg - 1.0
        return cond + update * k


class CFGZeroStar(_Formula):
    def __init__(self, info, params):
        super().__init__(info, params)
        n = int(self.params.get("zero_init_steps", 1))
        sigmas = info.sigmas
        self.zero_from = float(sigmas[min(n, len(sigmas) - 1) - 1]) if n > 0 and len(sigmas) > 1 else math.inf
        self.zero = False

    def mix(self, step):
        self.zero = float(main_of(step.sigma)) >= self.zero_from * (1.0 - 1e-6)  # the parts share the step
        return super().mix(step)

    def remix(self, step, part):
        ms, x, sigma = step.ms, step.x, step.sigma
        if self.zero:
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


class TCFG(_Formula):
    def remix(self, step, part):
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
    and the rest by `high` (FreSca); sound `[B, C, L]` has one such dim."""
    if t.ndim == 3:
        return frequency_scaled(t[..., None, :], low, high, cutoff)[..., 0, :]
    dims = (-2, -1)
    spec = torch.fft.fftshift(torch.fft.fftn(t.float(), dim=dims), dim=dims)
    h, w = t.shape[-2:]
    scale = torch.full((h, w), float(high), device=t.device)
    cy, cx, c = h // 2, w // 2, int(cutoff)
    scale[max(0, cy - c) : cy + c, max(0, cx - c) : cx + c] = float(low)
    spec = spec * scale
    return torch.fft.ifftn(torch.fft.ifftshift(spec, dim=dims), dim=dims).real.to(t.dtype)


class FreSca(_Formula):
    def remix(self, step, part):
        diff = frequency_scaled(step.cond - step.uncond, self.p("scale_low", 1.0), self.p("scale_high", 1.25),
                                int(self.params.get("freq_cutoff", 20)))
        return mix(self.mode, step.cfg, step.uncond + diff, step.uncond)


class _SiteHook(_Hook):
    """A hook that uses the attention call site: installed with the network use, counts layers per network call."""

    def __init__(self, info, params):
        super().__init__(info, params)
        self.handles: list[Any] = []
        self.test = None
        self.reached = 0

    def perturbed(self, step, kind):
        """The positive side once more with `kind` in place of the chosen self-attention calls."""
        site = S.site()
        before = site.perturbed
        with S.setting(perturb=(kind, self.test)):
            out = step.predict(step.positive)
        self.reached += site.perturbed - before
        return out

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


NO_LAYER = "no self-attention layer of this model is among the layers {}"


class PAG(_SiteHook):
    def guide(self, step):
        return step.guided + (step.cond - self.perturbed(step, "identity")) * self.p("scale", 3.0)

    def idle(self):
        return None if self.reached else NO_LAYER.format(self.params.get("layers", "auto"))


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
        self.steps = 0

    def install(self):
        if not self.native:
            S.acquire()
            self.test = S.layer_test(",".join(str(i) for i in self.layers), self.info.network)

    def restore(self):
        if not self.native:
            S.release()

    def guide(self, step):
        if not (self.bottom < float(main_of(step.sigma)) <= self.top):
            return None
        self.steps += 1
        skipped = step.predict(step.positive, {"skip_layers": list(self.layers)}) if self.native else self.perturbed(step, "skip")
        return step.guided + (step.cond - skipped) * self.p("scale", 3.0)

    def idle(self):
        if not self.steps:
            return "no step of this run lies between its start and end: make the window wider, or use more steps"
        return None if self.native or self.reached else NO_LAYER.format(self.params.get("layers", "7,8,9"))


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
        if x.ndim != 4:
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
        self.hits = 0
        self.alone = False  # the network refused prompts of different lengths in one call

    def install(self):
        S.acquire()

    def restore(self):
        S.release()

    def idle(self):
        return None if self.hits else "this model reads every prompt in a call of its own, and NAG compares two prompts inside one"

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
        if not tagged or self.alone:
            return call(x_in, t, sigma, rows, extra)
        n = len(rows)
        total = main_of(x_in).shape[0]
        b = total // n

        def block(v: Any, i: int) -> Any:
            return rows_of(v, i * b, (i + 1) * b)

        x2 = torch.cat([x_in, *(block(x_in, i) for i in tagged)])
        per_row = t.ndim > 0 and main_of(t).shape[0] == total
        t2 = torch.cat([t, *(block(t, i) for i in tagged)]) if per_row else t
        pairs = []
        for k, i in enumerate(tagged):
            spec = rows[i].extras[NAG_KEY]
            pairs.append((slice(i * b, (i + 1) * b), slice((n + k) * b, (n + k + 1) * b), float(spec["scale"]), float(spec["tau"]),
                          float(spec["alpha"])))
        s = S.site()
        before = s.nag_hits
        try:
            with S.setting(pairs=pairs):
                out = call(x2, t2, sigma, [*rows, *(self._twin(rows[i]) for i in tagged)], extra)
        except (RuntimeError, ValueError) as err:  # a network that takes no prompts of different lengths together (another error comes again)
            if is_out_of_memory(err) or all(rows[i].cross_attn.shape[1] == rows[i].extras[NAG_KEY]["context"].shape[1] for i in tagged):
                raise
            self.alone = True
            return call(x_in, t, sigma, rows, extra)
        self.hits += s.nag_hits - before
        return rows_of(PartState.of(out) if isinstance(out, dict) else out, 0, n * b)


class PerpNeg:
    """Perp-Neg (module docstring); built for a run whose positive entries carry `perp_neg`."""

    def __init__(self, info: Any) -> None:
        self.device = info.device
        self.empty: dict[int, Any] = {}

    def mix(self, step):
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
        empty = step.predict([entry], uncond=True)

        def perpendicular(step, part):
            e = part_of(empty, part)
            pos, neg = step.cond - e, step.uncond - e
            return neg - pos * (_dot(neg, pos) / _dot(pos, pos).clamp_min(1e-12))

        return step.formula(step.cond, empty, step.each(perpendicular) * float(spec.get("neg_scale", 1.0)))


def _unless_off(cls: type, name: str) -> Any:
    """The hook of `cls`, or none when its strength is 0: the user turned it off."""
    return lambda info, params: cls(info, params) if float(params.get(name, 1.0)) != 0.0 else None


HOOKS = {  # with the title of the node that sets it, which is what a warning calls it
    "guider.apg": (APG, "APG (adaptive projected guidance)"), "guider.cfg_zero_star": (CFGZeroStar, "CFG-Zero*"),
    "guider.tcfg": (TCFG, "TCFG (tangential damping CFG)"), "guider.mahiro": (Mahiro, "Mahiro guidance"),
    "guider.fresca": (FreSca, "FreSca (frequency-scaled guidance)"), "guider.pag": (_unless_off(PAG, "scale"), "PAG (perturbed-attention guidance)"),
    "guider.slg": (_unless_off(SLG, "scale"), "SLG (skip layer guidance)"),
    "guider.sag": (_unless_off(SAG, "scale"), "SAG (self-attention guidance, SD 1.x and SDXL)"), "guider.freeu": (FreeU, "FreeU (SD 1.x, SDXL)")}


def register_all() -> None:
    for hook_id, (factory, title) in HOOKS.items():
        extensions.register_hook(hook_id, factory, title=title)
    extensions.register_extension(NAG_KEY, lambda info, rows: NAG(info), title="NAG (normalized attention guidance)")
    extensions.register_extension(PERP_NEG_KEY, lambda info, rows: PerpNeg(info), title="Perp-Neg")
