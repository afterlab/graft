"""Gate-only stand-in for the sampler extension hook of contract control-media.md section 8 (owned by lane nodes).

Installed by the CT3 gate before any plugin is loaded, and only while `leaxer_core.sampling.extensions` does not
exist; once lane nodes lands the hook, `install()` returns False and the gate runs on the real one. No node
imports this file. What it provides, in the process that installs it:

- a `leaxer_core.sampling.extensions` module with `Region`, `SampleInfo`, `register` (the contract's API);
- `leaxer_core.sampling.run.sample(..., region=None)`: builds one extension per registered extras key present
  on any entry, joins their `entries()` to the network's own `ctx.models.use` (the same scope, so the memory
  mode places them together), calls `install` before the first step and `restore` in `finally`; the UNet
  adapter gets each call's sigma and the summed `down_block_additional_residuals` /
  `mid_block_additional_residual` of every extension; the FLUX adapter gets `controlnet_block_samples` /
  `controlnet_single_block_samples` summed per block (each extension expands them to the full block counts) and
  `controlnet_blocks_repeat=False` (other keyword arguments are merged);
- the two wirings that pass a region (lane nodes-image's part): every TiledUpscale tile samples with its padded
  tile rectangle in the upscaled frame, and `region_scope(...)` sets the region of the sampler calls inside it
  (the gate uses it for `CropToMask.crop -> Sampler.region` in the FaceDetailer graph).
Without any extension data the original code path runs unchanged.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch

DOWN = "down_block_additional_residuals"
MID = "mid_block_additional_residual"
FLUX_LISTS = ("controlnet_block_samples", "controlnet_single_block_samples")  # full block counts, summed per block


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int
    frame_width: int
    frame_height: int


@dataclass
class SampleInfo:
    ctx: Any
    model: Any
    kind: str
    arch: str
    ms: Any
    sigmas: torch.Tensor
    latent_shape: tuple[int, int, int, int]
    device: torch.device
    dtype: torch.dtype
    network: torch.nn.Module
    region: Region | None


_FACTORIES: dict[str, Callable[[SampleInfo, list[Any]], Any]] = {}
_REGION: list[Region | None] = [None]


def register(extras_key: str, factory: Callable[[SampleInfo, list[Any]], Any]) -> None:
    _FACTORIES[extras_key] = factory


@contextmanager
def region_scope(region: Region | None) -> Iterator[None]:
    """Sampler calls inside the block sample `region` (the emulated `Sampler.region` input)."""
    _REGION.append(region)
    try:
        yield
    finally:
        _REGION.pop()


@dataclass
class _Run:
    """One pending sampler call: what the patched pieces of `run.sample` need to know."""

    positive: Any
    negative: Any
    latent: Any
    req: Any
    region: Region | None
    extensions: list[Any] = field(default_factory=list)
    sigma: torch.Tensor | None = None


_RUNS: list[_Run] = []


def _merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part in parts:
        for k, v in part.items():
            if k == DOWN and k in out:
                out[k] = tuple(a + b for a, b in zip(out[k], v))
            elif k == MID and k in out:
                out[k] = out[k] + v
            elif k in FLUX_LISTS and k in out:
                out[k] = [a + b for a, b in zip(out[k], v)]
            elif isinstance(v, dict):
                out[k] = {**out.get(k, {}), **v}
            else:
                out[k] = v
    return out


class _Injecting:
    def __init__(self, module: torch.nn.Module):
        self.module, self.extra = module, {}

    def parameters(self):
        return self.module.parameters()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.module(*args, **kwargs, **self.extra)


class _Extended:
    """The adapter with every extension's kwargs for each call."""

    def __init__(self, adapter: Any, inject: _Injecting, run: _Run):
        self.adapter, self.inject, self.run = adapter, inject, run

    def __call__(self, x_in: torch.Tensor, t: torch.Tensor, entries: list[Any]) -> torch.Tensor:
        self.inject.extra = _merge([e.kwargs(x_in, t, self.run.sigma, entries) for e in self.run.extensions])
        try:
            return self.adapter(x_in, t, entries)
        finally:
            self.inject.extra = {}


def install() -> bool:
    """Install the stand-in; False (and nothing changed) when the core pack has the real hook."""
    import leaxer_core.sampling as sampling_pkg

    try:
        import leaxer_core.sampling.extensions  # noqa: F401
        return False
    except ImportError:
        pass
    from leaxer_core.loading.memory import make_room, memory_override, resolve_mode
    from leaxer_core.loras import engine
    from leaxer_core.loras.apply import sync
    from leaxer_core.sampling import nodes as sampler_nodes
    from leaxer_core.sampling import run
    from leaxer_core.sampling.model_sampling import SamplingSpec
    from leaxer_core.tiled import run as tiled

    module = types.ModuleType("leaxer_core.sampling.extensions")
    module.__doc__ = "Stand-in installed by leaxer_control.tools.seam_shim (gate only)."
    module.Region, module.SampleInfo, module.register = Region, SampleInfo, register
    sys.modules[module.__name__] = module
    sampling_pkg.extensions = module

    original_sample, original_use, original_adapter, original_guided = run.sample, run.use_model, run.adapter_for, run.Guided
    original_rect = tiled.render_rect

    def build(ctx: Any, handle: Any, entry: Any, r: _Run) -> list[Any]:
        rows = [*(r.positive.entries if r.positive is not None else []), *(r.negative.entries if r.negative is not None else [])]
        keys = [k for k in _FACTORIES if any(k in (e.extras or {}) for e in rows)]
        if not keys:
            return []
        spec = SamplingSpec.of(handle.descriptor, handle.arch)
        _, _, h, w = r.latent.samples.shape
        ms = spec.build(width=w * 8, height=h * 8)
        network = entry.module
        dtype = next(network.parameters()).dtype
        if spec.kind == "flow":  # FLUX computes in its descriptor's compute dtype whatever the storage (fp8, GGUF)
            dtype = {"fp16": torch.float16, "fp32": torch.float32}.get(str(handle.descriptor.get("compute_dtype")), torch.bfloat16)
        info = SampleInfo(ctx=ctx, model=handle, kind=spec.kind, arch=handle.arch, ms=ms, sigmas=run.sliced_sigmas(ms, r.req),
                          latent_shape=tuple(r.latent.samples.shape), device=torch.device(ctx.device),
                          dtype=dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16,
                          network=network, region=r.region)
        built = [_FACTORIES[k](info, rows) for k in keys]
        return [e for e in built if e is not None]

    @contextmanager
    def use_model(ctx: Any, handle: Any, *, device: Any = None) -> Iterator[Any]:
        r = _RUNS[-1] if _RUNS else None
        entry = ctx.models.materialize(handle)
        extensions = build(ctx, handle, entry, r) if r is not None else []
        if not extensions:
            with original_use(ctx, handle, device=device) as e:
                yield e
            return
        r.extensions = extensions
        mode = resolve_mode(ctx, handle.descriptor)
        joined = [x for ext in extensions for x in ext.entries()]
        with memory_override(ctx, mode):
            make_room(ctx, entry, mode, device)
            with ctx.models.use(entry, *joined, device=device):
                root = entry.module
                sync(root, engine.components(root, handle.arch), engine._patches(handle, engine.is_clip(handle.descriptor)),
                     str(handle.descriptor.get("name") or handle.key))
                installed = []
                try:
                    for ext in extensions:
                        ext.install()
                        installed.append(ext)
                    yield entry
                finally:
                    for ext in reversed(installed):
                        ext.restore()

    def adapter_for(kind: str, network: torch.nn.Module, device: Any, descriptor: dict[str, Any], *, guidance: bool) -> Any:
        r = _RUNS[-1] if _RUNS else None
        if r is None or not r.extensions:
            return original_adapter(kind, network, device, descriptor, guidance=guidance)
        inject = _Injecting(network)
        return _Extended(original_adapter(kind, inject, device, descriptor, guidance=guidance), inject, r)

    class Guided(original_guided):
        def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            if _RUNS:
                _RUNS[-1].sigma = sigma
            return super().__call__(x, sigma)

    def sample(ctx: Any, *, model: Any, positive: Any, negative: Any, latent: Any, req: Any, region: Region | None = None) -> Any:
        _RUNS.append(_Run(positive, negative, latent, req, region if region is not None else _REGION[-1]))
        try:
            return original_sample(ctx, model=model, positive=positive, negative=negative, latent=latent, req=req)
        finally:
            _RUNS.pop()

    def render_rect(ctx: Any, codec: Any, model: Any, positive: Any, negative: Any, out: torch.Tensor, core: Any, *,
                    padding: int, **kw: Any) -> None:
        height, width = out.shape[:2]
        crop = core.grown(padding, width, height)
        with region_scope(Region(crop.x, crop.y, crop.w, crop.h, width, height)):
            original_rect(ctx, codec, model, positive, negative, out, core, padding=padding, **kw)

    run.use_model, run.adapter_for, run.Guided, run.sample = use_model, adapter_for, Guided, sample
    sampler_nodes.sample = tiled.sample = sample
    tiled.render_rect = render_rect
    from leaxer_control import sampling as control_sampling
    from leaxer_control.ipadapter import extension as ip_extension

    control_sampling.register_control()
    ip_extension.register_ip_adapter()
    return True
