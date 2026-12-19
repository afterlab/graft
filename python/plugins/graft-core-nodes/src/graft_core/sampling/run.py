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
  the latent's token count (`family.latent.token_count`); masks of any rank (`latent.masks`). A latent with `parts`
  (joint audio-video) goes to `graft_core.sampling.state.sample_parts` (the parts sampler).
- CFG batch: with the family's `activation` estimate, the entries per call (4) are halved until 1.5x the estimate fits
  the free VRAM. The sampled latent is returned on the CPU.
- CFG modes, truncation, normalization, the unconditional layer skip and output heads come from `GuidanceSpec`
  (`guidance.py`); hooks and extensions may define `entry_weights` (the entry-combine hook) and `guide` (guiders).
- Two-expert (MoE) models: with the family's or descriptor's `experts` and a second model (`model_2`), each step runs
  the expert of its model time (high noise first, `until_t` boundaries) with its CFG (`cfg`, `cfg_2`); the samplers'
  history carries over the hand-off. The expert in use is placed through its own `use_model`, the previous one's use is
  left first (extensions are restored and installed again on the new network).
"""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from dataclasses import dataclass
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
from graft_core.sampling import extensions
from graft_core.sampling.ext.compile import regional as regional_compile
from graft_core.sampling.extensions import Region, SampleInfo
from graft_core.sampling.guidance import GuidanceSpec, Guided, time_fraction
from graft_core.sampling.model_sampling import ModelSampling, SamplingSpec
from graft_core.sampling.models import adapter_for, compute_dtype
from graft_core.sampling.samplers import SAMPLERS, NoiseSource, drops_penultimate
from graft_core.sampling.schedulers import SCHEDULERS, make_sigmas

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


class Inpaint:
    """Keeps the unmasked region on the original latent (module docstring). For an adapter with `per_token_time` the
    kept tokens are given clean (the original, not noised) with model time 0 (`Guided.time_mask`)."""

    def __init__(self, inner: Guided, ms: ModelSampling, mask: torch.Tensor, original: torch.Tensor, noise: torch.Tensor):
        mask = mask_for(mask, tuple(original.shape), original.device)
        self.inner, self.ms, self.m, self.original, self.noise = inner, ms, mask.clamp(0, 1), original, noise
        model = getattr(inner, "model", None)
        self.per_token = bool(getattr(model, "per_token_time", False))
        if self.per_token:
            patch = getattr(model, "token_patch", (1, 2, 2))
            inner.time_mask = token_mask(self.m.expand(original.shape[0], 1, *original.shape[2:]), patch)

    def blend(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return x * self.m + self.ms.noised(self.original, self.noise, sigma) * (1.0 - self.m)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        given = x * self.m + self.original * (1.0 - self.m) if self.per_token else self.blend(x, sigma)
        return self.inner(given, sigma) * self.m + self.original * (1.0 - self.m)


class Experts:
    """`Guided.on_sigma` for two-expert models: the expert of each step's model time (the first whose `until_t` it has
    not passed; high noise first), placed by `place(i)` (returns the network adapter) when it changes."""

    def __init__(self, bounds: list[float], cfgs: list[float], place: Any):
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
            guided.cfg = self.cfgs[i]
            self.current = i
            self.switches.append((float(sigma), i))


def _experts(guidance: GuidanceSpec, model: g.ModelHandle, model_2: g.ModelHandle | None, req: Request) -> tuple[list, list, list]:
    """(models, until_t bounds, cfgs) of the run: one model, or the two experts."""
    if model_2 is None:
        return [model], [0.0], [req.cfg]
    experts = guidance.experts
    if not experts:
        raise g.UserError(f"a second model was given, but a {model.arch} model has no expert boundary (sampling experts)")
    if len(experts) != 2:
        raise g.UserError(f"a {model.arch} model has {len(experts)} experts; the Sampler takes two")
    cfg_2 = req.cfg if req.cfg_2 is None else float(req.cfg_2)
    return [model, model_2], [float(experts[0].get("until_t", 0.0)), 0.0], [req.cfg, cfg_2]


def _entries(cond: Any, side: str) -> list[Any] | None:
    if cond is None:
        return None
    if not cond.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return list(cond.entries)


def _extensions(ctx: g.Context, model: g.ModelHandle, spec: SamplingSpec, ms: ModelSampling, sigmas: torch.Tensor, shape: tuple,
                rows: list[Any], region: Region | None) -> tuple[SampleInfo | None, list[Any]]:
    """The run's sampler hooks (from the model descriptor) and extensions (from the entries' extras). Each hook's or
    extension's `sigmas()` post-processes the schedule as soon as it is built (`info.sigmas` holds the result)."""
    hooks = extensions.hooks_of(model.descriptor)
    keys = extensions.keys_in(rows)
    if not keys and not hooks:
        return None, []
    module = ctx.models.materialize(model).module
    info = SampleInfo(ctx=ctx, model=model, kind=spec.kind, arch=model.arch, ms=ms, sigmas=sigmas, latent_shape=shape,
                      device=torch.device(ctx.device), dtype=compute_dtype(spec.kind, module, model.descriptor), network=module,
                      region=region)
    built = extensions.build_hooks(info, hooks)
    _apply_sigmas(info, built)
    exts = extensions.build(info, rows, keys) if keys else []
    _apply_sigmas(info, exts)
    built += exts
    if built:
        ctx.log.info("sampler extensions: %s%s", ", ".join(type(e).__name__ for e in built),
                     "" if region is None else f" on region {region.width}x{region.height}+{region.x}+{region.y} of "
                                               f"{region.frame_width}x{region.frame_height}")
    return info, built


def _apply_sigmas(info: SampleInfo, built: list[Any]) -> None:
    for e in built:
        hook = getattr(e, "sigmas", None)
        if callable(hook):
            out = hook(info.sigmas, info.ms)
            info.sigmas = torch.as_tensor(out, dtype=torch.float32).to(info.sigmas.device)


def _rank(layout: Any) -> int | None:
    return {"image": 4, "video": 5, "audio": 3}.get(layout.kind)


def _free_vram(device: Any) -> int | None:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(dev)
    return int(free + torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))


def with_call(descriptor: dict, positive: list[Any] | None, negative: list[Any] | None, cfg: float, masked: bool) -> dict:
    """The descriptor as `FamilySpec.activation` sees it in this run: `call` holds `prompts` (per conditioning entry the network is
    called with: its `text` tokens and the latent sizes [h, w] of its `references`) and `masked` (the latent has a noise mask)."""
    entries = [*(positive or []), *((negative or []) if cfg != 1.0 else [])]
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


def _parts_sampler():
    try:
        from graft_core.sampling.state import sample_parts
    except ModuleNotFoundError as exc:
        if exc.name != "graft_core.sampling.state":
            raise
        raise g.Unsupported("joint audio-video latents need the parts sampler (graft_core.sampling.state)") from exc
    return sample_parts


def sample(ctx: g.Context, *, model: g.ModelHandle, positive: Any, negative: Any, latent: g.LatentValue, req: Request,
           region: Region | None = None, model_2: g.ModelHandle | None = None) -> g.LatentValue:
    if req.sampler not in SAMPLERS:
        raise g.UserError(f"sampler must be one of {list(SAMPLERS)}, got {req.sampler!r}")
    if req.scheduler not in SCHEDULERS:
        raise g.UserError(f"scheduler must be one of {list(SCHEDULERS)}, got {req.scheduler!r}")
    if req.denoise <= 0.0 and req.sigmas is None:
        return latent
    if getattr(latent, "parts", None):
        return _parts_sampler()(ctx, model=model, positive=positive, negative=negative, latent=latent, req=req, region=region)
    family = find_family(model.arch)
    if family is None:
        raise g.Unsupported(f"no model family is registered for the {model.arch} architecture in this worker: the pack that "
                            f"provides it runs in another Python environment (a lock clash splits it off; graft env status names it)")
    spec = SamplingSpec.of(model.descriptor, model.arch)
    layout = family.layout(model.arch)
    samples = latent.samples
    rank = _rank(layout)
    if rank is not None and samples.ndim != rank:
        raise g.UserError(f"a {model.arch} model samples {layout.kind} latents of rank {rank}, this latent is {tuple(samples.shape)}")
    c = samples.shape[1]
    if c != layout.channels:
        raise g.UserError(f"a {model.arch} model samples {layout.channels}-channel latents, this latent has {c}")
    shape = tuple(int(n) for n in samples.shape)
    h, w = (shape[-2], shape[-1]) if len(shape) >= 4 else (0, 0)
    ms = spec.build(width=w * layout.spatial, height=h * layout.spatial, seq=None if len(shape) == 4 else token_count(layout, shape),
                    steps=req.steps)
    sigmas = sliced_sigmas(ms, req)
    if len(sigmas) < 2:
        return latent
    device = ctx.device
    sigmas = sigmas.to(device)
    positive_entries = _entries(positive, "positive")
    negative_entries = _entries(negative, "negative")
    info, exts = _extensions(ctx, model, spec, ms, sigmas, shape, [*(positive_entries or []), *(negative_entries or [])], region)
    if info is not None:
        sigmas = info.sigmas
        if len(sigmas) < 2:
            return latent
    noise = initial_noise(ctx, req.seed, shape, latent.batch_index)
    for e in exts:  # the noise hook (variation seed): draw(seed) gives another seed's noise of the same shape and items
        if callable(getattr(e, "noise", None)):
            noise = e.noise(noise, lambda s: initial_noise(ctx, int(s), shape, latent.batch_index))
    noise = noise.to(device, torch.float32)
    original = samples.to(device, torch.float32)
    if req.sigmas is None:
        full = req.add_noise and req.start_step <= 0 and req.denoise >= 1.0
    else:  # a wired schedule starts from pure noise when it starts at the top of the model's table
        full = req.add_noise and req.start_step <= 0 and float(sigmas[0]) >= float(ms.sigma_max) * (1.0 - 1e-6)
    x = ms.start(original, noise, sigmas[0], full=full) if req.add_noise else original
    ctx.log.info("%s/%s on %s (%s): %d steps, sigma %.4g -> %.4g, cfg %g, noise %s", req.sampler,
                 "wired sigmas" if req.sigmas is not None else req.scheduler, model.arch,
                 spec.kind if spec.kind == "flow" else spec.prediction + (" ztsnr" if spec.ztsnr else ""), len(sigmas) - 1,
                 float(sigmas[0]), float(sigmas[-1]), req.cfg, noise_hash(noise))
    if req.sigmas is not None or getattr(ms, "saved", None) is not None:  # a supplied schedule: name it in full
        ctx.log.info("sigma list (%s): [%s]", "wired" if req.sigmas is not None else "saved by the model or its adapter",
                     ", ".join(f"{float(s):.6g}" for s in sigmas))
    step = ctx.step_callback(len(sigmas) - 1, arch=model.arch)
    joined = [e for ext in exts for e in (ext.entries() if hasattr(ext, "entries") else [])]
    guidance = GuidanceSpec.of(model.descriptor, model.arch)
    models, bounds, cfgs = _experts(guidance, model, model_2, req)
    installed: list[Any] = []
    held = ExitStack()
    described: dict = {}

    def describe(handle: g.ModelHandle) -> dict:
        call = with_call(handle.descriptor, positive_entries, negative_entries, req.cfg, latent.noise_mask is not None)
        return fitting_cache(ctx, family, shape, call)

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
        entry = held.enter_context(use_model(ctx, handle, joined=joined, activation=call_bytes(family, shape, described)))
        idle_models_leave(ctx, family, shape, described, device)
        held.enter_context(regional_compile.using(entry.module, handle.descriptor))
        if info is not None:
            info.network = entry.module
        for ext in exts:
            if hasattr(ext, "install"):
                ext.install()
            installed.append(ext)
        if len(models) > 1:
            ctx.log.info("expert %d of %d (%s) from sigma %.4g", i + 1, len(models), handle.descriptor.get("name") or handle.key,
                         float(sigmas[0]) if i == 0 else float(bounds[i - 1]))
        return adapter_for(spec.kind, entry.module, device, described, guidance=spec.guidance)

    try:
        network = place(0)
        max_batch = cfg_batch(family, shape, described, device)
        if max_batch < 4:
            ctx.log.info("CFG batch: %d entries per network call (activation estimate vs free VRAM)", max_batch)
        guided = Guided(network, ms, positive_entries, negative_entries, cfg=req.cfg, rescale=req.cfg_rescale, max_batch=max_batch,
                        extensions=[e for e in exts if hasattr(e, "kwargs")],
                        wrappers=[e for e in exts if callable(getattr(e, "model_call", None))], device=device, guidance=guidance,
                        combiners=[e for e in exts if callable(getattr(e, "entry_weights", None))],
                        guiders=[e for e in exts if callable(getattr(e, "guide", None))])
        if len(models) > 1:
            guided.on_sigma = Experts(bounds, cfgs, place)
        denoise = guided if latent.noise_mask is None else Inpaint(guided, ms, latent.noise_mask, original, noise)
        out = SAMPLERS[req.sampler](denoise, x, sigmas, noise=NoiseSource(req.seed, x, sigmas),
                                    callback=lambda i, _x, x0: step(i, x0), space=ms.space)
        if isinstance(denoise, Inpaint):
            out = denoise.blend(out, sigmas[-1])
    finally:
        for ext in reversed(installed):
            if hasattr(ext, "restore"):
                ext.restore()
        held.close()
    return g.LatentValue(samples=out.float().cpu(), arch=latent.arch, noise_mask=latent.noise_mask, batch_index=latent.batch_index,
                         fps=getattr(latent, "fps", None), sample_rate=getattr(latent, "sample_rate", None))
