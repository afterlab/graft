"""One sampler run for the sampling nodes: model sampling from the descriptor, sigmas, slicing, initial
noise, inpaint blending, previews and the sampler itself under the model manager.

- Initial noise is `ctx.noise(seed, shape)`: one CPU generator, the batch drawn in order, then moved to
  the device; a latent with `batch_index` draws item i alone (`start_index = i`), so items of a batch
  reproduce one by one.
- Advanced slicing: `start_step` / `end_step` cut the sigma sequence; without `return_leftover_noise`
  the last kept sigma is set to 0 (denoise to the end); `add_noise = false` starts from the latent as is.
- Inpaint (`noise_mask`, 1 = repaint): at every model call the input is m * x + (1 - m) * noised(original,
  sigma) and the x0 estimate m * x0 + (1 - m) * original; the result is blended once more at the last
  sigma, so the unmasked region is the original (or the original noised to sigma_end with leftover noise).
- Extensions (`extensions.py`, contract control-media.md section 8): one per registered extras key present on any entry,
  built before the network is placed (their weights join its use), installed once the use is entered, restored in
  `finally` in reverse order; `region` (a tile or a crop in a larger frame) reaches them through `SampleInfo`.
- Sampler hooks (`extensions.register_hook`): the model descriptor's `sampler_hooks` list, built first; any hook or
  extension may define `sigmas(sigmas, ms)` (post-processes the schedule before the first step) and
  `model_call(call, ...)` (wraps the per-step network call, `guidance.py`) and `noise(noise, draw)` (replaces the initial
  noise; `draw(seed)` is another seed's). None defined: the run is unchanged.
- `sigmas` (the Sampler's optional input): a schedule that replaces the scheduler's (steps and denoise are then
  ignored; start / end step still slice it).
- N-D latents: the layout's kind fixes the rank (`[B, C, h, w]`, `[B, C, T, h, w]`, `[B, C, L]`); the flow shift sees
  the latent's token count (`family.latent.token_count`); masks of any rank (`latent.masks`). A `Run` has one `Part` per tensor of the
  latent: one, or several for a latent with `parts` (joint audio-video, `joint.py`); everything else is the same code.
- CFG batch: with the family's `activation` estimate, the entries per call (4) are halved until 1.5x the estimate fits
  the free VRAM. The sampled latent is returned on the CPU.
- CFG modes, truncation, normalization, the unconditional layer skip and output heads come from `GuidanceSpec`
  (`guidance.py`); hooks and extensions may define `entry_weights` (the entry-combine hook) and `guide` (guiders).
- Two-expert (MoE) models: with the family's or descriptor's `experts` and a second model (`model_2`), each step runs
  the expert of its model time (high noise first, `until_t` boundaries) with its CFG (`cfg`, `cfg_2`); the samplers'
  history carries over the hand-off. The expert in use is placed through its own `use_model`, the previous one's use is
  left first (extensions are restored and installed again on the new network).
- After the run every setting that had no effect is named in a warning (`settings.py`), also the Sampler's own inputs (`_report`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.components import attention
from graft_core.conditioning import references
from graft_core.family.latent import token_count
from graft_core.family.registry import find_family
from graft_core.latent.masks import mask_for
from graft_core.loras.engine import use_model
from graft_core.sampling import extensions, settings
from graft_core.sampling.ext.compile import regional as regional_compile
from graft_core.sampling.extensions import Region, SampleInfo
from graft_core.sampling.guidance import GuidanceSpec, Guided, time_fraction
from graft_core.sampling.model_sampling import ModelSampling, SamplingSpec
from graft_core.sampling.models import adapter_for, compute_dtype
from graft_core.sampling.samplers import SAMPLERS, NoiseSource, drops_penultimate
from graft_core.sampling.schedulers import SCHEDULERS, make_sigmas
from graft_core.sampling.state import PartAdapter, PartNoise, PartSampling, PartSigmas, PartState, part_seed

RANKS = {"image": 4, "video": 5, "audio": 3}  # of the latent, by the layout's kind
LORA_SHARE = 1.25  # of a call's estimate, with LoRAs that run beside the layers


@dataclass
class Request:
    seed: int
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    denoise: float = 1.0
    cfg_rescale: float = 0.0
    add_noise: bool = True
    start_step: int = 0
    end_step: int | None = None
    return_leftover_noise: bool = False
    sigmas: list[float] | None = None  # a wired schedule (replaces the scheduler's)
    cfg_2: float | None = None  # the second expert's CFG (two-expert models); None: cfg


def noise_hash(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def initial_noise(ctx: g.Context, seed: int, shape: tuple[int, ...], batch_index: list[int] | None) -> torch.Tensor:
    if not batch_index:
        return ctx.noise(seed, shape)
    return torch.cat([ctx.noise(seed, (1, *shape[1:]), start_index=int(i)) for i in batch_index])


def wired_sigmas(values: list[float]) -> torch.Tensor:
    """The Sampler's `sigmas` input as a schedule: float32, at least two values, never increasing."""
    sigmas = torch.tensor([float(v) for v in values], dtype=torch.float32)
    if len(sigmas) < 2:
        raise g.UserError("sigmas: a schedule needs at least two values (the last is usually 0)")
    if bool((sigmas[1:] > sigmas[:-1]).any()) or bool((sigmas < 0).any()):
        raise g.UserError("sigmas: the schedule must not increase and must not be negative")
    return sigmas


def sliced_sigmas(ms: ModelSampling, req: Request) -> torch.Tensor:
    if req.sigmas is not None:
        sigmas = wired_sigmas(req.sigmas)
    else:
        sigmas = make_sigmas(ms, req.scheduler, req.steps, req.denoise, discard_penultimate=drops_penultimate(req.sampler, ms.space))
    last = len(sigmas) - 1
    end = last if req.end_step is None else max(0, min(int(req.end_step), last))
    sigmas = sigmas[max(0, int(req.start_step)) : end + 1].clone()
    if end < last and not req.return_leftover_noise and len(sigmas):
        sigmas[-1] = 0.0
    return sigmas


def token_mask(mask: torch.Tensor, patch: tuple[int, ...]) -> torch.Tensor:
    """`[B, N]` from a latent mask `[B, 1, *dims]`: a token is noised (1) when any of its cells is, cells patched by
    `patch` per latent dim (row-major tokens, as the DiTs pack them)."""
    m = mask.float()
    k = tuple(patch)[-(m.ndim - 2):]
    pool = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[m.ndim - 2]
    return pool(m, kernel_size=k, stride=k).flatten(1)


class Part:
    """One tensor of the latent in a run: how it is sampled, where it starts from and what of it stays. A plain latent is one part, a joint
    audio-video latent has several (`joint.parts_of`)."""

    def __init__(self, samples: torch.Tensor, spec: SamplingSpec, ms: ModelSampling, req: Request, mask: Any = None, kept: bool = False):
        self.samples, self.spec, self.ms, self.req, self.mask, self.kept = samples, spec, ms, req, mask, kept
        self.shape = tuple(int(n) for n in samples.shape)
        self.sigmas = sliced_sigmas(ms, req)
        self.m: torch.Tensor | None = None

    def start(self, noise: torch.Tensor, device: Any) -> torch.Tensor:
        """The tensor the sampler starts from."""
        req, first = self.req, self.sigmas[0]
        self.noise = noise.to(device, torch.float32)
        self.original = self.samples.to(device, torch.float32)
        if self.mask is not None and not self.kept:
            self.m = mask_for(self.mask, self.shape, device).clamp(0, 1)
        if self.kept or not req.add_noise:
            return self.original
        if req.sigmas is None:
            top = req.denoise >= 1.0
        else:  # a wired schedule starts from pure noise when it starts at the top of the model's table
            top = float(first) >= float(self.ms.sigma_max) * (1.0 - 1e-6)
        return self.ms.start(self.original, self.noise, first, full=top and req.start_step <= 0)

    def blend(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """`x` with what stays noised to `sigma` (a kept part: clean)."""
        if self.kept:
            return self.original
        return x if self.m is None else x * self.m + self.ms.noised(self.original, self.noise, sigma) * (1.0 - self.m)

    def clean(self, x: torch.Tensor) -> torch.Tensor:
        """`x` with what stays as it is in the latent."""
        if self.kept:
            return self.original
        return x if self.m is None else x * self.m + self.original * (1.0 - self.m)


class Inpaint:
    """Keeps the unmasked region, and the kept parts, on the original latent (module docstring). For an adapter with `per_token_time` the
    kept tokens are given clean (the original, not noised) with model time 0 (`Guided.time_mask`)."""

    def __init__(self, inner: Guided, run: Run):
        self.inner, self.run = inner, run
        model = getattr(inner, "model", None)
        self.per_token = bool(getattr(model, "per_token_time", False))
        if self.per_token:
            m, shape = run.main.m, run.main.shape
            inner.time_mask = token_mask(m.expand(shape[0], 1, *shape[2:]), getattr(model, "token_patch", (1, 2, 2)))

    def blend(self, x: Any, sigma: Any) -> Any:
        return self.run.each(Part.blend, x, sigma)

    def __call__(self, x: Any, sigma: Any) -> Any:
        given = self.run.each(Part.clean, x) if self.per_token else self.blend(x, sigma)
        return self.run.each(Part.clean, self.inner(given, sigma))


class Experts:
    """`Guided.on_sigma` for two-expert models: the expert of each step's model time (the first whose `until_t` it has
    not passed; high noise first), placed by `place(i)` (returns the network adapter) when it changes. `cfgs`: (scale, the Sampler's number)."""

    def __init__(self, bounds: list[float], cfgs: list[tuple[float, float]], place: Any):
        self.bounds, self.cfgs, self.place = bounds, cfgs, place
        self.current: int | None = None
        self.switches: list[tuple[float, int]] = []

    def index(self, t: float) -> int:
        for i, bound in enumerate(self.bounds[:-1]):
            if t >= bound - 1e-9:
                return i
        return len(self.bounds) - 1

    def __call__(self, guided: Guided, sigma: torch.Tensor) -> None:
        i = self.index(time_fraction(guided.ms, sigma))
        if i != self.current:
            if self.current is not None:
                guided.model = self.place(i)
            guided.cfg, guided.cfg_input = self.cfgs[i]
            self.current = i
            self.switches.append((float(sigma), i))


def _experts(ctx: g.Context, family: Any, guidance: GuidanceSpec, model: g.ModelHandle, model_2: g.ModelHandle | None, req: Request,
             exts: list[Any]) -> tuple[list, list, list]:
    """(models, until_t bounds, cfgs) of the run: one model, or the two experts. Hooks and the schedule come from the first model; what only the
    second one has is named."""
    if model_2 is None:
        if req.cfg_2 is not None:
            settings.did_nothing(ctx, "CFG (second expert)", "no second expert is wired", "Set it to -1, or wire the low-noise model.")
        return [model], [0.0], [req.cfg]
    experts = guidance.experts
    if not experts:
        settings.did_nothing(ctx, "The second expert", f"{family.title} is one network for every step", "Take the second model out.")
        return [model], [0.0], [req.cfg]
    if len(experts) != 2:
        raise g.UserError(f"a {model.arch} model has {len(experts)} experts; the Sampler takes two")
    own, first = settings.on_model(model_2.descriptor), settings.on_model(model.descriptor)
    for name, (title, value) in own.items():
        if name in ("attention", "compile") or (first.get(name) == (title, value) and not any(getattr(e, "first_expert", None) == name for e in exts)):
            continue
        settings.did_nothing(ctx, f"{title} on the second expert", "one sampler run takes its settings from the first model",
                             "Put it on the first model: it then holds for the whole run." if name not in first else "")
    cfg_2 = req.cfg if req.cfg_2 is None else float(req.cfg_2)
    return [model, model_2], [float(experts[0].get("until_t", 0.0)), 0.0], [req.cfg, cfg_2]


def _entries(cond: Any, side: str) -> list[Any] | None:
    if cond is None:
        return None
    if not cond.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return list(cond.entries)


def _extensions(ctx: g.Context, model: g.ModelHandle, run: Any, rows: list[Any], region: Region | None,
                ledger: settings.Ledger) -> tuple[SampleInfo | None, list[Any]]:
    """The run's sampler hooks (from the model descriptor) and extensions (from the entries' extras). Each one's `sigmas()` post-processes
    the schedule as soon as it is built."""
    hooks, keys = extensions.hooks_of(model.descriptor), extensions.keys_in(rows)
    if not keys and not hooks:
        return None, []
    module = ctx.models.materialize(model).module
    info = SampleInfo(ctx=ctx, model=model, kind=run.spec.kind, arch=model.arch, ms=run.main_ms, sigmas=run.main_sigmas, latent_shape=run.shape,
                      device=torch.device(ctx.device), dtype=compute_dtype(run.spec.kind, module, model.descriptor), network=module,
                      region=region)
    built: list[Any] = []
    for make in (lambda: extensions.build_hooks(info, hooks), lambda: extensions.build(info, rows, keys)):  # the second sees the first's schedule
        for ext, title in make():
            built.append(ext)
            ledger.add(ext, title)
            if callable(getattr(ext, "sigmas", None)):
                info.sigmas = torch.as_tensor(ext.sigmas(info.sigmas, info.ms), dtype=torch.float32).to(info.sigmas.device)
                ledger.called([ext])
    run.main_sigmas = info.sigmas
    if built:
        ctx.log.info("sampler extensions: %s%s", ", ".join(type(e).__name__ for e in built),
                     "" if region is None else f" on region {region.width}x{region.height}+{region.x}+{region.y} of "
                                               f"{region.frame_width}x{region.frame_height}")
    return info, built


def _free_vram(device: Any) -> int | None:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(dev)
    return int(free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))


def with_call(descriptor: dict, positive: list[Any] | None, negative: list[Any] | None, cfg: float, masked: bool) -> dict:
    """The descriptor as `FamilySpec.activation` sees it in this run: `call` holds `prompts` (per conditioning entry the network is
    called with: its `text` tokens and the latent sizes [h, w] of its `references`) and `masked` (the latent has a noise mask)."""
    two = not GuidanceSpec.of(descriptor, str(descriptor.get("arch") or "")).one_pass(cfg)
    entries = [*(positive or []), *((negative or []) if two else [])]
    prompts = [{"text": 0 if e.cross_attn is None else int(e.cross_attn.shape[1]),
                "references": [[int(n) for n in r.latent.shape[-2:]] for r in references.of(e)]} for e in entries]
    return {**descriptor, "call": {"prompts": prompts, "masked": bool(masked)}}


def fitting_cache(ctx: g.Context, family: Any, shape: tuple[int, ...], descriptor: dict) -> dict:
    """`descriptor` with its KV cache turned off when a call with the cache does not fit the card beside a streamed model, or ran out of
    memory before: every step then reads the prompt and its pictures again, which is slower and gives the same picture (48.6 dB apart by rounding)."""
    fits = getattr(ctx.models, "fits", None)
    without = {**descriptor, "kv_cache": False}
    need, least = call_bytes(family, shape, descriptor), call_bytes(family, shape, without)
    if fits is None or need <= least or (fits(need) and not getattr(ctx, "oom_retry", False)):
        return descriptor
    ctx.log.info("the KV cache needs %.1f GB, more than fits beside the model: every step reads the prompt and its pictures again", (need - least) / 1e9)
    return without


def call_bytes(family: Any, shape: tuple[int, ...], descriptor: dict) -> int:
    """The family's estimate of a call with one entry (0 without one), plus what LoRAs take that run beside the layers: a
    quantised layer keeps its output and the LoRA's together (Wan 14B at 832x480x81 took 1.23x its plain call)."""
    estimate = getattr(family, "activation", None)
    need = 0 if estimate is None else int(estimate(shape, 1, descriptor))
    return int(need * LORA_SHARE) if descriptor.get("patches") else need


def idle_models_leave(ctx: Any, family: Any, shape: tuple[int, ...], descriptor: dict, device: Any, free: int | None = None) -> None:
    """With the network placed (in use, so it stays): models of earlier nodes (a text encoder, a mask or vision model)
    leave the card until 1.5x the family's estimate of a call with one entry is free."""
    estimate = getattr(family, "activation", None)
    trim = getattr(ctx.models, "trim", None)
    free = _free_vram(device) if free is None else free
    if estimate is None or trim is None or free is None:
        return
    want = int(1.5 * float(estimate(shape, 1, descriptor)))
    if want > free:
        trim(want)


def cfg_batch(family: Any, shape: tuple[int, ...], descriptor: dict, device: Any, free: int | None = None, top: int = 4) -> int:
    """Entries per network call: `top`, halved until 1.5x the family's activation estimate fits the free VRAM (no
    estimate, or no accelerator: `top`). A clip always runs one entry per call: a batch of two is as fast (Wan 2.2 5B at
    1280x704: 5.7 against 5.8 s a step, 2.1 1.3B at 832x480: 1.53 against 1.56), but it rounds differently, and over the steps that moves
    the legs of a walking animal (28 dB): the clip would depend on the memory that is free."""
    if len(shape) == 5 and shape[2] > 1:
        return 1
    estimate = getattr(family, "activation", None)
    if estimate is None:
        return top
    free = _free_vram(device) if free is None else free
    if free is None:
        return top
    n = top
    while n > 1 and 1.5 * float(estimate(shape, n, descriptor)) > free:
        n //= 2
    return n


def size_of(layout: Any, shape: tuple[int, ...]) -> dict[str, Any]:
    """What `SamplingSpec.build` takes of a latent: its picture's sides and, for all but pictures, its token count."""
    h, w = (shape[-2], shape[-1]) if len(shape) >= 4 else (0, 0)
    return {"width": w * layout.spatial, "height": h * layout.spatial, "seq": None if len(shape) == 4 else token_count(layout, shape)}


def _part(family: Any, model: g.ModelHandle, latent: g.LatentValue, req: Request) -> Part:
    """A plain latent's one part."""
    layout, samples = family.layout(model.arch), latent.samples
    rank = RANKS.get(layout.kind)
    if rank is not None and samples.ndim != rank:
        raise g.UserError(f"a {model.arch} model samples {layout.kind} latents of rank {rank}, this latent is {tuple(samples.shape)}")
    if samples.shape[1] != layout.channels:
        raise g.UserError(f"a {model.arch} model samples {layout.channels}-channel latents, this latent has {samples.shape[1]}")
    spec = SamplingSpec.of(model.descriptor, model.arch)
    return Part(samples, spec, spec.build(**size_of(layout, tuple(samples.shape)), steps=req.steps), req, latent.noise_mask)


class Run:
    """One run over a latent. The samplers, the network and the extensions see a plain latent as its tensor and a joint one as a `PartState`;
    each step of the run is written once, for one part (`each`)."""

    def __init__(self, family: Any, model: g.ModelHandle, latent: g.LatentValue, req: Request):
        from graft_core.sampling import joint

        self.latent, self.req, self.joint = latent, req, joint if latent.parts else None
        self.parts: dict[str, Part] = joint.parts_of(family, model, latent, req) if latent.parts else {"": _part(family, model, latent, req)}
        self.main = next(iter(self.parts.values()))
        self.spec, self.main_ms, self.shape = self.main.spec, self.main.ms, self.main.shape
        self.ms = self.main.ms if self.joint is None else PartSampling({k: p.ms for k, p in self.parts.items()}, {k for k, p in self.parts.items() if p.kept})

    def each(self, fn: Callable[..., Any], *values: Any) -> Any:
        """`fn(part, *values)`; of a joint latent for every part, with that part's values, as one `PartState`."""
        if self.joint is None:
            return fn(self.main, *values)
        return PartState({k: fn(p, *(v[k] for v in values)) for k, p in self.parts.items()})

    @property
    def main_sigmas(self) -> torch.Tensor:
        return self.main.sigmas

    @main_sigmas.setter
    def main_sigmas(self, value: torch.Tensor) -> None:
        self.main.sigmas = value

    @property
    def done(self) -> bool:
        """Nothing to sample: the latent goes on as it is."""
        return all(p.kept for p in self.parts.values()) or len(self.main_sigmas) < 2

    def check(self, rows: list[Any]) -> None:
        """Refuses what a joint latent cannot take."""
        if self.joint is not None:
            self.joint.check(self.parts, rows)

    def start(self, draw: Any, device: Any) -> Any:
        """The state the sampler starts from; `draw(seed, shape, own)` is the starting noise of one part."""
        seeds = [lambda seed, i=i: part_seed(seed, i) for i in range(len(self.parts))]
        for p in self.parts.values():
            p.sigmas = p.sigmas.to(device)
        self.schedule = self.main.sigmas if self.joint is None else PartSigmas({k: p.sigmas for k, p in self.parts.items()})
        noise = {k: draw(own(self.req.seed), p.shape, own) for own, (k, p) in zip(seeds, self.parts.items())}
        return self.each(lambda p, n: p.start(n, device), noise[""] if self.joint is None else noise)

    def describe(self) -> str:
        return "; ".join(f"{k} kept, noise {noise_hash(p.noise)}" if p.kept else
                         f"{k} sigma {float(p.sigmas[0]):.4g} -> {float(p.sigmas[-1]):.4g}, noise {noise_hash(p.noise)}".lstrip()
                         for k, p in self.parts.items())

    def network(self, adapter: Any) -> Any:
        return adapter if self.joint is None else PartAdapter(adapter)

    def denoiser(self, guided: Guided) -> Any:
        return Inpaint(guided, self) if any(p.kept or p.m is not None for p in self.parts.values()) else guided

    def step_noise(self, x: Any) -> Any:
        return (NoiseSource if self.joint is None else PartNoise)(self.req.seed, x, self.schedule)

    def shown(self, x0: Any) -> torch.Tensor | None:
        return x0 if self.joint is None else self.joint.preview(x0)

    def result(self, out: Any) -> g.LatentValue:
        if self.joint is None:
            return replace(self.latent, samples=out.float().cpu())
        parts = {k: out[k].float().cpu() for k in self.parts}
        return replace(self.latent, samples=next(iter(parts.values())), parts=parts)


def sample(ctx: g.Context, *, model: g.ModelHandle, positive: Any, negative: Any, latent: g.LatentValue, req: Request,
           region: Region | None = None, model_2: g.ModelHandle | None = None) -> g.LatentValue:
    if req.sampler not in SAMPLERS:
        raise g.UserError(f"sampler must be one of {list(SAMPLERS)}, got {req.sampler!r}")
    if req.scheduler not in SCHEDULERS:
        raise g.UserError(f"scheduler must be one of {list(SCHEDULERS)}, got {req.scheduler!r}")
    if req.denoise <= 0.0 and req.sigmas is None:
        return latent
    family = find_family(model.arch)
    if family is None:
        raise g.Unsupported(f"no model family is registered for the {model.arch} architecture in this worker: the pack that "
                            f"provides it runs in another Python environment (a lock clash splits it off; graft env status names it)")
    run = Run(family, model, latent, req)
    if run.done:
        return latent
    device = ctx.device
    run.main_sigmas = run.main_sigmas.to(device)
    sides = _entries(positive, "positive"), _entries(negative, "negative")
    rows = [e for side in sides for e in side or []]
    ledger = settings.Ledger(ctx, f"this {family.title} model")
    info, exts = _extensions(ctx, model, run, rows, region, ledger)
    if run.done:
        return latent
    run.check(rows)
    guidance = GuidanceSpec.of(model.descriptor, model.arch)
    models, bounds, given = _experts(ctx, family, guidance, model, model_2, req, exts)

    def scale(cfg: float) -> float:
        """The CFG scale of the formula for a number on the Sampler."""
        for e in exts:
            if callable(getattr(e, "_cfg", None)):  # families/alpha_cfg.py
                cfg = float(e._cfg(cfg, sides[0]))
                ledger.called([e])
        return cfg

    cfgs = [scale(c) for c in given]

    def draw(seed: int, shape: tuple[int, ...], own: Any = int) -> torch.Tensor:
        """The starting noise of `seed`, as the extensions change it; `own(seed)` is another seed's for this tensor (a part has its own)."""
        noise = initial_noise(ctx, seed, shape, latent.batch_index)
        for e in exts:
            if callable(getattr(e, "noise", None)):
                noise = e.noise(noise, lambda s: initial_noise(ctx, own(int(s)), shape, latent.batch_index))
                ledger.called([e])
        return noise

    x, spec = run.start(draw, device), run.spec
    ctx.log.info("%s/%s on %s (%s): %d steps, cfg %g, %s", req.sampler, "wired sigmas" if req.sigmas is not None else req.scheduler, model.arch,
                 spec.kind if spec.kind == "flow" else spec.prediction + (" ztsnr" if spec.ztsnr else ""), len(run.schedule) - 1, req.cfg,
                 run.describe())
    if req.sigmas is not None or getattr(run.main_ms, "saved", None) is not None:  # a supplied schedule: name it in full
        ctx.log.info("sigma list (%s): [%s]", "wired" if req.sigmas is not None else "saved by the model or its adapter",
                     ", ".join(f"{float(s):.6g}" for s in run.main_sigmas))
    step = ctx.step_callback(len(run.schedule) - 1, arch=model.arch)
    joined = [e for ext in exts for e in (ext.entries() if hasattr(ext, "entries") else [])]
    installed: list[Any] = []
    held = ExitStack()
    described: dict = {}
    one_pass = all(guidance.one_pass(c) for c in cfgs)

    def describe(handle: g.ModelHandle) -> dict:
        call = with_call(handle.descriptor, *sides, next((c for c in cfgs if not guidance.one_pass(c)), cfgs[0]), latent.noise_mask is not None)
        return fitting_cache(ctx, family, run.shape, call)

    def place(i: int) -> Any:
        """Leave the previous expert's use (extensions restored), enter expert i's, install the extensions on it."""
        nonlocal held, described
        for ext in reversed(installed):
            if hasattr(ext, "restore"):
                ext.restore()
        installed.clear()
        held.close()
        held = ExitStack()
        handle = models[i]
        held.enter_context(attention.using(handle.descriptor.get("attention")))
        described = describe(handle)
        entry = held.enter_context(use_model(ctx, handle, joined=joined, activation=call_bytes(family, run.shape, described)))
        idle_models_leave(ctx, family, run.shape, described, device)
        held.enter_context(regional_compile.using(entry.module, handle.descriptor))
        for title, why in (("Model attention", attention.missing(handle.descriptor.get("attention"))),
                           ("Compile model", regional_compile.idle(entry.module, handle.descriptor))):
            if why:
                settings.did_nothing(ctx, title, why)
        if info is not None:
            info.network = entry.module
        for ext in exts:
            if hasattr(ext, "install"):
                ext.install()
                ledger.installed(ext)
            installed.append(ext)
        if len(models) > 1:
            ctx.log.info("expert %d of %d (%s) from sigma %.4g", i + 1, len(models), handle.descriptor.get("name") or handle.key,
                         float(run.main_sigmas[0]) if i == 0 else float(bounds[i - 1]))
        ledger.networks.append(run.network(adapter_for(spec.kind, entry.module, device, described, guidance=spec.guidance)))
        return ledger.networks[-1]

    failed: tuple[Any, Any, Any] = (None, None, None)
    try:
        network = place(0)
        max_batch = cfg_batch(family, run.shape, described, device)
        if max_batch < 4:
            ctx.log.info("CFG batch: %d entries per network call (activation estimate vs free VRAM)", max_batch)
        guided = Guided(network, run.ms, *sides, cfg=cfgs[0], cfg_input=given[0], rescale=req.cfg_rescale, max_batch=max_batch, exts=exts, ledger=ledger, device=device,
                        guidance=guidance)
        if len(models) > 1:
            guided.on_sigma = Experts(bounds, list(zip(cfgs, given)), place)
        denoise = run.denoiser(guided)
        out = SAMPLERS[req.sampler](denoise, x, run.schedule, noise=run.step_noise(x),
                                    callback=lambda i, _x, x0: step(i, run.shown(x0)), space=run.ms.space)
        if denoise is not guided:
            out = denoise.blend(out, run.schedule[len(run.schedule) - 1])
    except BaseException as e:
        failed = (type(e), e, e.__traceback__)
        raise
    finally:
        for ext in reversed(installed):
            if hasattr(ext, "restore"):
                ext.restore()
        held.__exit__(*failed)  # with the error: the model manager plans the retry from how it ran out of memory
        del failed  # it holds the frames of the failed run, and their tensors
    _report(ctx, family, guidance, req, sides, one_pass, lambda cfg: guidance.one_pass(scale(cfg)), ledger)
    return run.result(out)


def _report(ctx: g.Context, family: Any, guidance: GuidanceSpec, req: Request, sides: tuple[Any, Any], one_pass: bool, runs_one: Callable[[float], bool],
            ledger: settings.Ledger) -> None:
    """Names what was set for this run and had no effect: the Sampler's own inputs here, hooks, extensions and what nodes put on the prompts by
    the ledger. `runs_one`: whether a CFG of the Sampler runs one pass."""
    negative = sides[1]
    why, off = None, 0 if runs_one(0.0) else 1  # off: the CFG that runs one pass
    if guidance.mode == "none" or (guidance.distilled and (one_pass or not negative)):
        why = f"{family.title} is distilled: it ran one pass, without CFG or a negative prompt"
        if req.cfg != 1.0 or negative:
            unused = [f"CFG {req.cfg:g}"] * (req.cfg != 1.0) + ["The negative prompt" if req.cfg == 1.0 else "the negative prompt"] * bool(negative)
            settings.did_nothing(ctx, " and ".join(unused), why, "Set CFG to 1 and leave the negative prompt out.")
    elif guidance.distilled:
        settings.tell(ctx, f"CFG {req.cfg:g} with a negative prompt runs two passes a step, and {family.title} is distilled for one: the run takes "
                           "twice as long and can look overdone. Set CFG to 1 and leave the negative prompt out.")
    elif not negative:
        why = f"it changes how CFG mixes two prompts, and no negative prompt is wired. Wire one and set CFG above {off}"
        if not runs_one(req.cfg):
            settings.did_nothing(ctx, f"CFG {req.cfg:g}", "it needs a negative prompt, and none is wired", f"Wire one, or set CFG to {off}.")
    elif one_pass:
        why = f"it changes how CFG mixes two prompts, and this CFG runs one. Set CFG above {off}"
        ctx.log.info("CFG %g runs one pass: the negative prompt is not used", req.cfg)
    if req.cfg_rescale and not ledger.rescaled:
        settings.did_nothing(ctx, "CFG rescale", why or "no step mixed two prompts")
    ledger.report(why, [e for side in sides for e in side or []])
