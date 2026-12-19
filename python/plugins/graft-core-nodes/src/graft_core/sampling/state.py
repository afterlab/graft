"""Joint audio-video sampling: one sampler run over a latent with named `parts` (`LatentValue.parts`, layout kind "av").

- `PartState`: a dict of tensors (one per part, in the latent's part order) with element-wise arithmetic, the torch
  functions (`__torch_function__`) and the tensor methods mapped over the parts, so the samplers in `samplers.py` and
  `Guided` run on it unchanged. `repeat`, `chunk` and `std` act on each part's batch axis and on each part's own dims.
- One `ModelSampling` per part (`PartSampling`), from the descriptor's `sampling.per_part.<name>` block, then (for the
  main part) the descriptor's own `sampling` block, then the family's `SamplingDefaults.per_part[<name>]`, then the
  family's defaults. Every part has its own sigma schedule (H3: video shift 12, audio shift 3) of the same length: the
  step index is shared. A wired `sigmas` list replaces the main part's schedule only. With `shared_schedule` in the
  descriptor's `sampling` block every part at the main part's denoise takes the main part's schedule (LTX-2).
- Guiders and entry combiners (hooks or extensions with `guide` / `entry_weights`) run as in a single-part run; a
  guider sees PartStates.
- One network call per step: the adapter gets `x_in` and `t` as PartStates (index them by part name) and returns a
  dict (or PartState) of per-part predictions.
- Per-part denoise: the descriptor's `sampling.per_part.<name>.denoise` (node AVPartSampling) times the Sampler's
  denoise. A part at denoise 0, or whose noise mask is all 0, is kept: the network sees it clean at model time 0 and it
  comes back unchanged. Per-part noise masks are `LatentValue.part_masks` (the main part may use `noise_mask`); a
  partial mask blends as the single-part inpaint path does (`run.Inpaint`).
- Noise: the main part draws `ctx.noise(seed)` exactly as a single-part run would; part k > 0 uses the seed
  `part_seed(seed, k)`, so parts never share noise. Ancestral and SDE noise follows the same rule. Each part's noise
  hash is logged.
- Previews show the main video part (its middle latent frame); progress and cancel run every step as for one part.
"""

from __future__ import annotations

from collections.abc import Callable, ItemsView, Mapping, ValuesView
from typing import Any

import graft as g
import torch

from graft_core.family.latent import token_count
from graft_core.family.registry import find_family
from graft_core.latent.masks import mask_for
from graft_core.loras.engine import use_model
from graft_core.sampling.guidance import Guided
from graft_core.sampling.model_sampling import SamplingSpec
from graft_core.sampling.models import adapter_for
from graft_core.sampling.samplers import SAMPLERS, NoiseSource

_SEED_STEP = 0x9E3779B97F4A7C15
_RANKS = {"image": 4, "video": 5, "audio": 3}


def part_seed(seed: int, k: int) -> int:
    """The noise seed of part `k` (0 is the main part: the seed itself)."""
    return int(seed) if k == 0 else (int(seed) + k * _SEED_STEP) % (1 << 63)


def _keys_of(args: Any) -> tuple[str, ...] | None:
    if isinstance(args, PartState):
        return args.keys()
    if isinstance(args, (list, tuple)):
        for a in args:
            k = _keys_of(a)
            if k is not None:
                return k
    if isinstance(args, dict):
        return _keys_of(list(args.values()))
    return None


def _pick(value: Any, key: str) -> Any:
    if isinstance(value, PartState):
        return value[key]
    if isinstance(value, list):
        return [_pick(v, key) for v in value]
    if isinstance(value, tuple):
        return tuple(_pick(v, key) for v in value)
    if isinstance(value, dict):
        return {k: _pick(v, key) for k, v in value.items()}
    return value


class PartState:
    """Tensors by part name with element-wise arithmetic (module docstring)."""

    __slots__ = ("_d",)

    def __init__(self, parts: dict[str, Any]):
        if not parts:
            raise ValueError("a PartState needs at least one part")
        object.__setattr__(self, "_d", dict(parts))

    @classmethod
    def of(cls, value: PartState | Mapping[str, Any]) -> PartState:
        return value if isinstance(value, PartState) else cls(dict(value))

    # -- mapping --
    def keys(self) -> tuple[str, ...]:
        return tuple(self._d)

    def items(self) -> ItemsView[str, Any]:
        return self._d.items()

    def values(self) -> ValuesView[Any]:
        return self._d.values()

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def __contains__(self, key: object) -> bool:
        return key in self._d

    def __iter__(self):
        return iter(self._d)

    def __len__(self) -> int:
        return len(self._d)

    def dict(self) -> dict[str, Any]:
        return dict(self._d)

    def map(self, fn: Callable[[Any], Any]) -> PartState:
        return PartState({k: fn(v) for k, v in self._d.items()})

    def __repr__(self) -> str:
        return "PartState(" + ", ".join(f"{k}={tuple(getattr(v, 'shape', ()))}" for k, v in self._d.items()) + ")"

    # -- element-wise --
    def _zip(self, other: Any, fn) -> PartState:
        if isinstance(other, PartState):
            if other.keys() != self.keys():
                raise ValueError(f"parts differ: {self.keys()} vs {other.keys()}")
            return PartState({k: fn(v, other[k]) for k, v in self._d.items()})
        return PartState({k: fn(v, other) for k, v in self._d.items()})

    def __add__(self, o): return self._zip(o, lambda a, b: a + b)
    def __radd__(self, o): return self._zip(o, lambda a, b: b + a)
    def __sub__(self, o): return self._zip(o, lambda a, b: a - b)
    def __rsub__(self, o): return self._zip(o, lambda a, b: b - a)
    def __mul__(self, o): return self._zip(o, lambda a, b: a * b)
    def __rmul__(self, o): return self._zip(o, lambda a, b: b * a)
    def __truediv__(self, o): return self._zip(o, lambda a, b: a / b)
    def __rtruediv__(self, o): return self._zip(o, lambda a, b: b / a)
    def __pow__(self, o): return self._zip(o, lambda a, b: a ** b)
    def __rpow__(self, o): return self._zip(o, lambda a, b: b ** a)
    def __neg__(self): return self.map(lambda a: -a)
    def __abs__(self): return self.map(abs)
    def __lt__(self, o): return self._zip(o, lambda a, b: a < b)
    def __le__(self, o): return self._zip(o, lambda a, b: a <= b)
    def __gt__(self, o): return self._zip(o, lambda a, b: a > b)
    def __ge__(self, o): return self._zip(o, lambda a, b: a >= b)
    def __eq__(self, o): return self._zip(o, lambda a, b: a == b)  # type: ignore[override]
    def __ne__(self, o): return self._zip(o, lambda a, b: a != b)  # type: ignore[override]
    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        return all(bool(v) for v in self._d.values())

    def __float__(self) -> float:
        """Only when every part holds the same scalar (one shared schedule)."""
        got = {float(v) for v in self._d.values()}
        if len(got) != 1:
            raise g.UserError("this sampler needs one sigma schedule for every part; the parts' schedules differ "
                              "(use euler, euler_ancestral, the dpmpp samplers or ddim)")
        return got.pop()

    # -- shape-aware --
    @property
    def ndim(self) -> int:
        return max(int(v.ndim) for v in self._d.values())

    def repeat(self, n: int, *_rest: int) -> PartState:
        """`n` copies along each part's batch axis (the other sizes are ignored: each part keeps its own rank)."""
        return self.map(lambda v: v if v.ndim == 0 else v.repeat(n, *[1] * (v.ndim - 1)))

    def chunk(self, n: int, dim: int = 0) -> list[PartState]:
        pieces = {k: v.chunk(n, dim) for k, v in self._d.items()}
        count = min(len(p) for p in pieces.values())
        return [PartState({k: p[i] for k, p in pieces.items()}) for i in range(count)]

    def std(self, dim: Any = None, keepdim: bool = False, **kw: Any) -> PartState:
        """Per item over each part's own non-batch dims (the `dim` given for the joint value is ignored)."""
        return self.map(lambda v: v.std(dim=tuple(range(1, v.ndim)), keepdim=keepdim, **kw))

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") or name == "_d":
            raise AttributeError(name)
        attrs = {k: getattr(v, name) for k, v in self._d.items()}
        if all(callable(a) for a in attrs.values()):
            def call(*args: Any, **kwargs: Any) -> PartState:
                return PartState({k: a(*_pick(args, k), **_pick(kwargs, k)) for k, a in attrs.items()})
            return call
        first = next(iter(attrs.values()))
        if all(a == first for a in attrs.values()) and not torch.is_tensor(first):
            return first  # dtype, device: shared by every part
        return PartState(attrs)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        keys = _keys_of(args) or _keys_of(kwargs)
        return PartState({k: func(*_pick(args, k), **_pick(kwargs, k)) for k in keys})


class PartSigmas:
    """Per-part sigma schedules of one length: `[i]` is the step's PartState of scalars; `tolist()` gives the
    samplers' zero tests (0 only where every part is 0)."""

    def __init__(self, parts: dict[str, torch.Tensor]):
        lengths = {len(v) for v in parts.values()}
        if len(lengths) != 1:
            raise g.UserError(f"the parts' sigma schedules differ in length: { {k: len(v) for k, v in parts.items()} }")
        self.parts = dict(parts)

    def __len__(self) -> int:
        return len(next(iter(self.parts.values())))

    def __getitem__(self, i: Any) -> Any:
        if isinstance(i, slice):
            return PartSigmas({k: v[i] for k, v in self.parts.items()})
        return PartState({k: v[i] for k, v in self.parts.items()})

    def __setitem__(self, i: Any, value: Any) -> None:
        for k, v in self.parts.items():
            v[i] = value[k] if isinstance(value, PartState) else value

    def clone(self) -> PartSigmas:
        return PartSigmas({k: v.clone() for k, v in self.parts.items()})

    def tolist(self) -> list[float]:
        rows = [v.tolist() for v in self.parts.values()]
        return [0.0 if all(r[i] == 0 for r in rows) else max(r[i] for r in rows) for i in range(len(self))]

    def to(self, *a: Any, **kw: Any) -> PartSigmas:
        return PartSigmas({k: v.to(*a, **kw) for k, v in self.parts.items()})


class PartSampling:
    """One `ModelSampling` per part behind the ModelSampling surface `Guided` and the samplers use; `kept` parts see
    model time 0 and c_in 1 (they are given clean)."""

    def __init__(self, parts: dict[str, Any], kept: set[str] | frozenset[str] = frozenset()):
        self.parts, self.kept = dict(parts), frozenset(kept)
        spaces = {type(ms.space) for ms in self.parts.values()}
        if len(spaces) != 1:
            raise g.Unsupported("the parts of this latent sample in different noise spaces (flow and discrete)")
        self.space = next(iter(self.parts.values())).space
        self.main = next(iter(self.parts))

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.parts[self.main].sigma_max

    def _each(self, name: str, *args: Any) -> PartState:
        keys = _keys_of(args)
        return PartState({k: getattr(self.parts[k], name)(*_pick(args, k)) for k in keys})

    def c_in(self, sigma):
        out = self._each("c_in", sigma)
        return PartState({k: torch.ones_like(sigma[k]) if k in self.kept else v for k, v in out.items()})

    def model_time(self, sigma):
        return PartState({k: torch.zeros_like(sigma[k]) if k in self.kept else self.parts[k].model_time(sigma[k]) for k in sigma.keys()})

    def to_x0(self, pred, x, sigma):
        return self._each("to_x0", pred, x, sigma)

    def from_x0(self, x0, x, sigma):
        return self._each("from_x0", x0, x, sigma)

    def noised(self, x0, noise, sigma):
        return self._each("noised", x0, noise, sigma)


class PartNoise:
    """`NoiseSource` per part (seeds by `part_seed`)."""

    def __init__(self, seed: int, x: PartState, sigmas: PartSigmas):
        self.sources = {k: NoiseSource(part_seed(seed, i), x[k], sigmas.parts[k]) for i, k in enumerate(x.keys())}

    def ancestral(self) -> PartState:
        return PartState({k: s.ancestral() for k, s in self.sources.items()})

    def brownian(self, sigma: PartState, sigma_next: PartState) -> PartState:
        return PartState({k: s.brownian(sigma[k], sigma_next[k]) for k, s in self.sources.items()})


class PartAdapter:
    """The family adapter, its per-part output as a PartState."""

    def __init__(self, network: Any):
        self.network = network
        self.batch_tokens = getattr(network, "batch_tokens", None)

    def __call__(self, x_in: PartState, t: PartState, entries: list[Any], extra: dict | None = None) -> PartState:
        out = self.network(x_in, t, entries) if extra is None else self.network(x_in, t, entries, extra)
        if not isinstance(out, (dict, PartState)):
            raise g.Unsupported("the network of a joint audio-video model must return one prediction per part")
        out = PartState.of(out)
        if out.keys() != x_in.keys():
            raise g.Unsupported(f"the network returned parts {out.keys()}, the latent has {x_in.keys()}")
        return out


class PartInpaint:
    """Kept parts (given clean, returned unchanged) and per-part noise masks (`run.Inpaint`'s blend per part)."""

    def __init__(self, inner: Guided, pms: PartSampling, masks: dict[str, torch.Tensor], original: PartState, noise: PartState):
        self.inner, self.pms, self.original, self.noise = inner, pms, original, noise
        self.kept = pms.kept
        self.masks = {k: m for k, m in masks.items() if k not in self.kept}

    def _given(self, x: PartState, sigma: PartState) -> PartState:
        out = {}
        for k, v in x.items():
            if k in self.kept:
                out[k] = self.original[k]
            elif k in self.masks:
                m = self.masks[k]
                out[k] = v * m + self.pms.parts[k].noised(self.original[k], self.noise[k], sigma[k]) * (1.0 - m)
            else:
                out[k] = v
        return PartState(out)

    def blend(self, x: PartState, sigma: PartState) -> PartState:
        return self._given(x, sigma)

    def __call__(self, x: PartState, sigma: PartState) -> PartState:
        x0 = self.inner(self._given(x, sigma), sigma)
        out = {}
        for k, v in x0.items():
            if k in self.kept:
                out[k] = self.original[k]
            elif k in self.masks:
                m = self.masks[k]
                out[k] = v * m + self.original[k] * (1.0 - m)
            else:
                out[k] = v
        return PartState(out)


def _part_spec(model: g.ModelHandle, family: Any, name: str, main: bool) -> tuple[SamplingSpec, dict]:
    """The part's SamplingSpec and its descriptor block (module docstring: the precedence)."""
    descriptor = model.descriptor
    top = dict(descriptor.get("sampling") or {})
    own = dict((top.get("per_part") or {}).get(name) or {})
    defaults = family.sampling(model.arch)
    d = (defaults.per_part or {}).get(name) or defaults
    block = {"kind": d.kind, "prediction": d.prediction, "ztsnr": d.ztsnr, "shift": dict(d.shift), "guidance": d.guidance_embed}
    if main:
        block.update({k: v for k, v in top.items() if k != "per_part"})
    block.update(own)
    return SamplingSpec.of({"sampling": block}, model.arch), own


def _preview(x0: PartState, main: str) -> torch.Tensor | None:
    """What the preview shows: the main part's first latent frame, still a video latent [B, C, 1, h, w] so the worker can use
    the family's tiny video decoder (a later frame decoded without the ones before it comes out too bright), or the main
    part itself (image)."""
    for k in (main, *x0.keys()):
        v = x0[k]
        if v.ndim == 5:
            return v[:, :, :1]
        if v.ndim == 4:
            return v
    return None


def sample_parts(ctx: g.Context, *, model: g.ModelHandle, positive: Any, negative: Any, latent: g.LatentValue, req: Any,
                 region: Any = None) -> g.LatentValue:
    from graft_core.sampling.run import Request, _entries, _extensions, cfg_batch, initial_noise, noise_hash, sliced_sigmas

    family = find_family(model.arch)
    if family is None:
        raise g.Unsupported(f"no model family is registered for the {model.arch} architecture")
    layout = family.layout(model.arch)
    if layout.kind != "av" or not layout.parts:
        raise g.UserError(f"a {model.arch} model samples {layout.kind} latents; this latent has parts {list(latent.parts)}")
    names = list(latent.parts)
    if set(names) != set(layout.parts):
        raise g.UserError(f"a {model.arch} latent has the parts {list(layout.parts)}, this one has {names}")
    shapes: dict[str, tuple[int, ...]] = {}
    for k in names:
        t, part = latent.parts[k], layout.parts[k]
        rank = _RANKS.get(part.kind)
        if rank is not None and t.ndim != rank:
            raise g.UserError(f"the {k} part of a {model.arch} latent has rank {rank}, this one is {tuple(t.shape)}")
        if t.shape[1] != part.channels:
            raise g.UserError(f"the {k} part of a {model.arch} latent has {part.channels} channels, this one has {t.shape[1]}")
        shapes[k] = tuple(int(n) for n in t.shape)
    main = names[0]
    masks_in = dict(getattr(latent, "part_masks", None) or {})
    if latent.noise_mask is not None and main not in masks_in:
        masks_in[main] = latent.noise_mask

    specs, mss, sigmas, kept, full = {}, {}, {}, set(), {}
    shared = bool((model.descriptor.get("sampling") or {}).get("shared_schedule"))
    main_denoise = float(((model.descriptor.get("sampling") or {}).get("per_part") or {}).get(main, {}).get("denoise", 1.0))
    for k in names:
        spec, own = _part_spec(model, family, k, k == main)
        shape, part = shapes[k], layout.parts[k]
        h, w = (shape[-2], shape[-1]) if len(shape) >= 4 else (0, 0)
        ms = spec.build(width=w * part.spatial, height=h * part.spatial, seq=None if len(shape) == 4 else token_count(part, shape),
                        steps=req.steps)
        denoise = float(req.denoise) * float(own.get("denoise", 1.0))
        mask = masks_in.get(k)
        if denoise <= 0.0 or (mask is not None and float(torch.as_tensor(mask).float().max()) <= 0.0):
            kept.add(k)
            denoise = float(req.denoise) or 1.0  # its schedule only keeps the sampler's arithmetic finite
        wired = req.sigmas if k == main else None
        part_req = Request(seed=req.seed, steps=req.steps, cfg=req.cfg, sampler=req.sampler, scheduler=req.scheduler,
                           denoise=min(1.0, denoise), add_noise=req.add_noise, start_step=req.start_step, end_step=req.end_step,
                           return_leftover_noise=req.return_leftover_noise, sigmas=wired)
        if wired is None and req.sigmas is not None:  # the other parts: the scheduler's schedule of the wired list's length
            part_req.steps = max(1, len(req.sigmas) - 1)
        specs[k], mss[k], sigmas[k] = spec, ms, sliced_sigmas(ms, part_req)
        if shared and k != main and k not in kept and float(own.get("denoise", 1.0)) == main_denoise:
            # one schedule for every part (LTX-2 schedules the audio with the video's shift): the main part's schedule
            mss[k], sigmas[k], full[k] = mss[main], sigmas[main].clone(), full[main]
            continue
        if wired is None:
            full[k] = part_req.add_noise and part_req.start_step <= 0 and part_req.denoise >= 1.0
        else:
            full[k] = part_req.add_noise and part_req.start_step <= 0 and float(sigmas[k][0]) >= float(ms.sigma_max) * (1.0 - 1e-6)
    if len(kept) == len(names):
        return latent
    if len(next(iter(sigmas.values()))) < 2:
        return latent
    device = ctx.device
    positive_entries = _entries(positive, "positive")
    negative_entries = _entries(negative, "negative")
    for e in [*(positive_entries or []), *(negative_entries or [])]:
        if (e.extras or {}).get("mask") is not None or (e.extras or {}).get("area") is not None:
            raise g.UserError("masked or area conditioning is not supported on joint audio-video latents")
    info, exts = _extensions(ctx, model, specs[main], mss[main], sigmas[main].to(device), shapes[main],
                             [*(positive_entries or []), *(negative_entries or [])], region)
    if info is not None:
        sigmas[main] = info.sigmas
    sig = PartSigmas({k: v.to(device) for k, v in sigmas.items()})
    if len(sig) < 2:
        return latent
    if req.sampler == "uni_pc" and any(not torch.equal(sig.parts[main], v) for v in sig.parts.values()):
        raise g.UserError("uni_pc needs one sigma schedule for every part; the parts' schedules differ "
                          "(use euler, euler_ancestral, the dpmpp samplers or ddim)")
    noise = PartState({k: initial_noise(ctx, part_seed(req.seed, i), shapes[k], latent.batch_index).to(device, torch.float32)
                       for i, k in enumerate(names)})
    original = PartState({k: latent.parts[k].to(device, torch.float32) for k in names})
    first = sig[0]
    x = PartState({k: mss[k].start(original[k], noise[k], first[k], full=full[k]) if req.add_noise and k not in kept else original[k]
                   for k in names})
    pms = PartSampling(mss, kept)
    ctx.log.info("%s/%s on %s (%s), %d steps, cfg %g: %s", req.sampler, "wired sigmas" if req.sigmas is not None else req.scheduler,
                 model.arch, specs[main].kind, len(sig) - 1, req.cfg,
                 "; ".join(f"{k} {'kept' if k in kept else f'sigma {float(sig.parts[k][0]):.4g} -> {float(sig.parts[k][-1]):.4g}'}"
                           f" noise {noise_hash(noise[k])}" for k in names))
    step = ctx.step_callback(len(sig) - 1, arch=model.arch)
    masks = {k: mask_for(m, shapes[k], device).clamp(0, 1) for k, m in masks_in.items() if k not in kept}
    joined = [e for ext in exts for e in (ext.entries() if hasattr(ext, "entries") else [])]
    with use_model(ctx, model, joined=joined) as entry:
        installed: list[Any] = []
        try:
            if info is not None:
                info.network = entry.module
            for ext in exts:
                if hasattr(ext, "install"):
                    ext.install()
                installed.append(ext)
            network = PartAdapter(adapter_for(specs[main].kind, entry.module, device, model.descriptor, guidance=specs[main].guidance))
            max_batch = cfg_batch(family, shapes[main], model.descriptor, device)
            guided = Guided(network, pms, positive_entries, negative_entries, cfg=req.cfg, rescale=req.cfg_rescale, max_batch=max_batch,
                            extensions=[e for e in exts if hasattr(e, "kwargs")],
                            wrappers=[e for e in exts if callable(getattr(e, "model_call", None))], device=device,
                            combiners=[e for e in exts if callable(getattr(e, "entry_weights", None))],
                            guiders=[e for e in exts if callable(getattr(e, "guide", None))])
            denoise = PartInpaint(guided, pms, masks, original, noise) if (masks or kept) else guided
            out = SAMPLERS[req.sampler](denoise, x, sig, noise=PartNoise(req.seed, x, sig),
                                        callback=lambda i, _x, x0: step(i, _preview(x0, main)), space=pms.space)
            if isinstance(denoise, PartInpaint):
                out = denoise.blend(out, sig[len(sig) - 1])
        finally:
            for ext in reversed(installed):
                if hasattr(ext, "restore"):
                    ext.restore()
    parts = {k: out[k].float().cpu() for k in names}
    return g.LatentValue(samples=parts[main], arch=latent.arch, noise_mask=latent.noise_mask, batch_index=latent.batch_index,
                         parts=parts, part_masks=getattr(latent, "part_masks", None), fps=getattr(latent, "fps", None),
                         sample_rate=getattr(latent, "sample_rate", None))
