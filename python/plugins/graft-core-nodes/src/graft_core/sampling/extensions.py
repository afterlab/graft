"""The sampler extension hook (contract control-media.md section 8): other plugins act inside every sampling path.

A plugin registers a factory for an extras key (`register_extension("control", factory)`). For each sampler run, `sample()` calls the
factory of every registered key that appears in the extras of any positive or negative conditioning entry, with the run's
`SampleInfo` and all of its entries; a factory may return None (nothing would change). For the extensions it got:

- `entries()`: model-manager entries joined to the network's own `ctx.models.use(...)` (inside `use_model`, so the LoRA patch
  set and the extension weights are resident together and follow the same memory mode);
- `install()` after that use is entered and before the first step; `restore()` always, in `finally`, in reverse order;
- `kwargs(x_in, t, sigma, rows)` before every network call (even when it returns {}): extra keyword arguments for that call,
  batch-aligned with `x_in` (`rows` are the call's entries, `x_in` holds `len(rows)` copies of the batch). The adapters merge
  them with `merge()`: SDXL `down_block_additional_residuals` summed element-wise and `mid_block_additional_residual` summed;
  FLUX `controlnet_block_samples` / `controlnet_single_block_samples` (each extension expands them to the transformer's full block
  counts) summed per block and passed with `controlnet_blocks_repeat=False`; dict arguments (`cross_attention_kwargs`,
  `joint_attention_kwargs`) merged.

Sampler hooks (`register_hook(id, factory)`) come from the model instead: a node that returns a model with a hook appends
`{"id": ..., **params}` to the descriptor's `sampler_hooks` (`with_hook`), and every run of that model builds
`factory(info, params)` first. Hooks and extensions may define any of `entries`, `install`, `restore`, `kwargs` and
two more:

- `sigmas(sigmas, ms) -> sigmas`: post-processes the run's schedule (after the scheduler or the wired `sigmas` input
  and the start / end slicing) before the first step; `info.sigmas` holds the result;
- `model_call(call, x_in, t, sigma, rows, extra) -> prediction`: wraps the per-step network call (step caches, Detail
  Daemon, area conditioning); `call` takes the same arguments and runs the next wrapper or the network.

Without any registered key in the entries and no hooks on the model, nothing is built and the network call is exactly the
one without this module.
`Region` places the sampled latent in a larger frame (a tile of a tiled upscale, a detection crop) so hints and masks given in
frame space can be cut to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

DOWN = "down_block_additional_residuals"
MID = "mid_block_additional_residual"
FLUX_LISTS = ("controlnet_block_samples", "controlnet_single_block_samples")


@dataclass(frozen=True)
class Region:
    """Where the sampled latent sits in a larger frame, in pixels of that frame."""

    x: int
    y: int
    width: int
    height: int
    frame_width: int
    frame_height: int


@dataclass
class SampleInfo:
    """What an extension factory knows about one sampler run. `dtype` is the network's compute dtype (what residuals are
    returned in); `network` is the live module (refreshed once the model-manager use is entered)."""

    ctx: Any
    model: Any
    kind: str  # discrete | flow
    arch: str
    ms: Any  # ModelSampling, incl. percent_to_sigma(p)
    sigmas: torch.Tensor
    latent_shape: tuple[int, ...]  # [B, C, h, w] image, [B, C, T, h, w] video, [B, C, L] audio
    device: torch.device
    dtype: torch.dtype
    network: torch.nn.Module
    region: Region | None


class Extension(Protocol):
    def entries(self) -> list[Any]: ...

    def install(self) -> None: ...

    def restore(self) -> None: ...

    def kwargs(self, x_in: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, rows: list[Any]) -> dict[str, Any]: ...


Factory = Callable[[SampleInfo, list[Any]], "Extension | None"]
_FACTORIES: dict[str, Factory] = {}


def register_extension(extras_key: str, factory: Factory) -> None:
    """Build an extension with `factory(info, rows)` for every sampler run whose entries carry `extras_key`."""
    _FACTORIES[str(extras_key)] = factory


def keys_in(rows: list[Any]) -> list[str]:
    """The registered keys present in any entry's extras, in registration order."""
    return [k for k in _FACTORIES if any(k in (e.extras or {}) for e in rows)]


def build(info: SampleInfo, rows: list[Any], keys: list[str]) -> list[Extension]:
    built = (_FACTORIES[k](info, rows) for k in keys)
    return [e for e in built if e is not None]


HookFactory = Callable[[SampleInfo, dict], "Any | None"]
_HOOKS: dict[str, HookFactory] = {}
HOOKS_KEY = "sampler_hooks"


def register_hook(hook_id: str, factory: HookFactory) -> None:
    """Build `factory(info, params)` for every sampler run of a model whose descriptor lists `{"id": hook_id, ...}`."""
    _HOOKS[str(hook_id)] = factory


def with_hook(descriptor: dict[str, Any], hook_id: str, **params: Any) -> dict[str, Any]:
    """A copy of `descriptor` with one more sampler hook (a hook of the same id is replaced)."""
    hooks = [h for h in (descriptor.get(HOOKS_KEY) or []) if h.get("id") != hook_id]
    return {**descriptor, HOOKS_KEY: [*hooks, {"id": str(hook_id), **params}]}


def hooks_of(descriptor: dict[str, Any]) -> list[dict[str, Any]]:
    return list(descriptor.get(HOOKS_KEY) or [])


def build_hooks(info: SampleInfo, hooks: list[dict[str, Any]]) -> list[Any]:
    out = []
    for spec in hooks:
        factory = _HOOKS.get(str(spec.get("id")))
        if factory is None:
            raise LookupError(f"the model has the sampler hook {spec.get('id')!r}, which no loaded plugin registers")
        hook = factory(info, {k: v for k, v in spec.items() if k != "id"})
        if hook is not None:
            out.append(hook)
    return out


def region_of(value: Any) -> Region | None:
    """A `Region` from the sampler's `region` input: a `graft.core.crop` value (source rectangle and image size) or a Region."""
    if value is None or isinstance(value, Region):
        return value
    try:
        return Region(int(value.x), int(value.y), int(value.width), int(value.height), int(value.image_width), int(value.image_height))
    except AttributeError as exc:
        raise ValueError(f"region: expected a crop region, got {type(value).__name__}") from exc


def merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One call's keyword arguments from every extension's `kwargs()` (module docstring)."""
    out: dict[str, Any] = {}
    for part in parts:
        for k, v in part.items():
            if k not in out:
                out[k] = dict(v) if isinstance(v, dict) else v
            elif k == DOWN:
                out[k] = tuple(a + b for a, b in zip(out[k], v, strict=True))
            elif k == MID:
                out[k] = out[k] + v
            elif k in FLUX_LISTS:
                out[k] = [a + b for a, b in zip(out[k], v, strict=True)]
            elif isinstance(v, dict):
                out[k] = {**out[k], **v}
            else:
                raise ValueError(f"two sampler extensions pass {k!r}; only residuals and dict arguments merge")
    return out
