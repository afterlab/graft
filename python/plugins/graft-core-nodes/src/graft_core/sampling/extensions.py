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
`factory(info, params)` first. Both may define any method of
`Extension`. One that did nothing in a run is named in a warning (`settings.Ledger`).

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
    """What a factory knows about the sampler run it builds an extension for. Graft makes it; read its fields by name, a later version can
    have more. Of a joint audio-video latent it describes the main part (the picture)."""

    ctx: Any  # the node's context (log, device, models, cancel)
    model: Any  # the ModelHandle, its descriptor with the hooks
    kind: str  # discrete | flow
    arch: str
    ms: Any  # ModelSampling, incl. percent_to_sigma(p)
    sigmas: torch.Tensor  # the run's schedule, after the extensions before this one changed it
    latent_shape: tuple[int, ...]  # [B, C, h, w] image, [B, C, T, h, w] video, [B, C, L] audio
    device: torch.device
    dtype: torch.dtype  # the network's compute dtype (what residuals are returned in)
    network: torch.nn.Module  # the live module; placed, and of the expert in use, from `install` on
    region: Region | None  # where the latent sits in a larger frame (a tile, a crop)


class Extension(Protocol):
    """What a factory returns: any object with the methods it needs. Every method is optional; the sampler calls the ones that are
    there, in this order. `x_in`, `t`, `sigma` and the estimates of a step are tensors, or a `PartState` (one tensor per part) when the
    latent is joint audio-video.
    """

    def sigmas(self, sigmas: torch.Tensor, ms: Any) -> torch.Tensor:
        """The run's schedule, changed before the first step (descending, same device)."""
        ...

    def noise(self, noise: torch.Tensor, draw: Callable[[int], torch.Tensor]) -> torch.Tensor:
        """The starting noise; `draw(seed)` gives another seed's noise of the same shape. Of a joint latent: called once per part."""
        ...

    def entries(self) -> list[Any]:
        """Model-manager entries (weights of the extension) to place together with the network."""
        ...

    def install(self) -> None:
        """Once the network is placed, before the first step (again after a hand-off to the second expert)."""
        ...

    def restore(self) -> None:
        """Undo `install`; always called, in reverse order, also after an error."""
        ...

    def kwargs(self, x_in: Any, t: Any, sigma: Any, rows: list[Any]) -> dict[str, Any]:
        """Extra keyword arguments of the network call for these rows (`merge`)."""
        ...

    def model_call(self, call: Callable[..., Any], x_in: Any, t: Any, sigma: Any, rows: list[Any], extra: Any) -> Any:
        """Wraps a network call: `call(x_in, t, sigma, rows, extra)` runs the next wrapper or the network."""
        ...

    def entry_weights(self, entries: list[Any], like: Any, sigma: Any) -> list[Any] | None:
        """One weight per entry of a side (a number or a tensor that broadcasts to the prediction); None leaves the side to the next."""
        ...

    def mix(self, step: Any) -> Any:
        """Replaces the model's CFG formula for this step (`GuideStep`): the new estimate, or None to leave it. One `mix` acts in a run: the
        last one wired, unless one has the attribute `own_formula = True`, which says that the model was made with that formula."""
        ...

    def guide(self, step: Any) -> Any:
        """Changes the guided estimate (`step.guided`) after the CFG mix and CFG rescale: the new one, or None to keep it."""
        ...

    def idle(self) -> str | None:
        """After the run: why this had no effect, as the end of "X did nothing in this run: ...", or None. End it with a full
        stop when it says what to do instead. "" when doing nothing was right, so that nothing is said. Without `idle` a warning
        still names an extension that the sampler had no use for."""
        ...


Factory = Callable[[SampleInfo, list[Any]], "Extension | None"]  # (info, the run's entries)
HookFactory = Callable[[SampleInfo, dict[str, Any]], "Extension | None"]  # (info, what `with_hook` was given)
_FACTORIES: dict[str, Factory] = {}
_HOOKS: dict[str, HookFactory] = {}
_TITLES: dict[str, str] = {}
HOOKS_KEY = "sampler_hooks"


def register_extension(extras_key: str, factory: Factory, *, title: str | None = None) -> None:
    """Build an extension with `factory(info, rows)` for every sampler run whose conditioning entries (`rows`) carry `extras_key`.
    `title` is what the user calls it, the title of the node that adds it: warnings name it so (default: the key)."""
    _FACTORIES[str(extras_key)] = factory
    _TITLES[str(extras_key)] = title or str(extras_key)


def title_of(name: str) -> str:
    """The title an extras key or a hook id was registered with, else the name itself."""
    return _TITLES.get(name, name)


def keys_in(rows: list[Any]) -> list[str]:
    """The registered keys present in any entry's extras, in registration order."""
    return [k for k in _FACTORIES if any(k in (e.extras or {}) for e in rows)]


def build(info: SampleInfo, rows: list[Any], keys: list[str]) -> list[tuple[Extension, str]]:
    """The extensions of `keys`, each with its title."""
    built = ((_FACTORIES[k](info, rows), title_of(k)) for k in keys)
    return [(e, title) for e, title in built if e is not None]


def register_hook(hook_id: str, factory: HookFactory, *, title: str | None = None) -> None:
    """Build `factory(info, params)` for every sampler run of a model whose descriptor lists `{"id": hook_id, ...}` (`with_hook`).
    `title` as in `register_extension`."""
    _HOOKS[str(hook_id)] = factory
    _TITLES[str(hook_id)] = title or str(hook_id)


def with_hook(descriptor: dict[str, Any], hook_id: str, **params: Any) -> dict[str, Any]:
    """A copy of `descriptor` with one more sampler hook (a hook of the same id is replaced)."""
    hooks = [h for h in (descriptor.get(HOOKS_KEY) or []) if h.get("id") != hook_id]
    return {**descriptor, HOOKS_KEY: [*hooks, {"id": str(hook_id), **params}]}


def hooks_of(descriptor: dict[str, Any]) -> list[dict[str, Any]]:
    return list(descriptor.get(HOOKS_KEY) or [])


def build_hooks(info: SampleInfo, hooks: list[dict[str, Any]]) -> list[tuple[Extension, str]]:
    """The extensions of a model's hooks, each with its title."""
    out = []
    for spec in hooks:
        factory = _HOOKS.get(str(spec.get("id")))
        if factory is None:
            raise LookupError(f"the model has the sampler hook {spec.get('id')!r}, which no loaded plugin registers")
        hook = factory(info, {k: v for k, v in spec.items() if k != "id"})
        if hook is not None:
            out.append((hook, title_of(str(spec.get("id")))))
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
