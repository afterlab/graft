"""Model patches: `model_patch` files (ControlNet-union-style patch weights, VACE, LLLite, IC side networks) attached to
a network's patch points (`graft_core.patches.point` / `run_blocks`) for one sampler run.

A patch kind registers how to recognise its files and what to attach:

    register_kind("fun_union", detect=lambda keys, meta: ..., build=lambda tensors, meta: nn.Module,
                  attach=lambda module, info, params: {"<arch>.block.3.post": fn, ...})

`detect(keys, metadata)` says whether a file is of that kind; `build(tensors, metadata)` makes the patch module (its
weights; the model manager keeps it, so it is loaded once and placed with the network in the same memory mode);
`attach(module, info, params)` returns the patches by hook-point name for this run (`info` is the sampler's
`SampleInfo`: model time, arch, latent shape; `params` the node's: strength and the kind's own). A patch is
`fn(hidden, ctx) -> hidden` (`patches.Patch`).

`ApplyModelPatch` adds `{file, kind, strength, ...}` to the `patches` list of the model's `model_patch` sampler hook
(`sampling.extensions.with_hook`); for each run the hook joins the patch modules to the network's model-manager use,
attaches every patch once the use is entered and detaches them when the run ends, so a model without the hook (or the
same model after the run) computes exactly what it computed before. Several patches stack in list order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graft_core import patches
from graft_core.sampling import extensions

HOOK_ID = "model_patch"


@dataclass(frozen=True)
class Kind:
    name: str
    detect: Callable[[Iterable[str], Mapping[str, Any]], bool]
    build: Callable[[Mapping[str, Any], Mapping[str, Any]], Any]
    attach: Callable[[Any, Any, dict], Mapping[str, patches.Patch]]
    load: Callable[[Path], Any] | None = None  # reads the file itself (quantised patch files); else safetensors -> build
    control: bool = False  # needs a control image: applied by ApplyControlPatch on the conditioning (patches.control)


_KINDS: dict[str, Kind] = {}


def register_kind(name: str, *, detect, build=None, attach=None, load=None, control: bool = False) -> None:
    _KINDS[str(name)] = Kind(str(name), detect, build, attach, load, bool(control))


def kind_of(name: str) -> Kind | None:
    return _KINDS.get(str(name))


def kinds() -> list[str]:
    return list(_KINDS)


def detect_kind(keys: Iterable[str], metadata: Mapping[str, Any]) -> str | None:
    keys = list(keys)
    hits = [k.name for k in _KINDS.values() if k.detect(keys, metadata)]
    return hits[0] if len(hits) == 1 else None


def read_header(path: Path) -> tuple[list[str], dict[str, Any]]:
    from safetensors import safe_open

    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"{path.name}: model patches are read as safetensors only (pickle formats can run code)")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return list(handle.keys()), dict(handle.metadata() or {})


def load_module(path: Path, kind: Kind) -> Any:
    """The patch module of a file (CPU, eval, no grad)."""
    if kind.load is not None:
        module = kind.load(Path(path))
        return module.eval().requires_grad_(False) if hasattr(module, "eval") else module
    return _load(path, kind)


def _load(path: Path, kind: Kind) -> Any:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors = {k: handle.get_tensor(k) for k in handle.keys()}
        meta = dict(handle.metadata() or {})
    module = kind.build(tensors, meta)
    return module.eval().requires_grad_(False) if hasattr(module, "eval") else module


def patch_key(file: Mapping[str, Any], kind: str) -> str:
    return f"model_patch:{kind}:{file['sha256']}"


class AttachedPatches:
    """The sampler hook: every patch file of the model for one run (module docstring)."""

    def __init__(self, info: Any, items: list[dict[str, Any]]):
        self.info, self.items, self.loaded = info, items, []
        for params in items:
            file = params["file"]
            kind = _KINDS.get(str(params["kind"]))
            if kind is None:
                raise LookupError(f"{file.get('name')}: no loaded plugin handles model patches of kind {params['kind']!r}")
            path = Path(file["path"])
            if kind.control:
                raise LookupError(f"{file.get('name')}: a {kind.name} patch needs a control image; apply it with Apply control patch")
            entry = info.ctx.models.get(patch_key(file, kind.name), load=lambda path=path, kind=kind: load_module(path, kind),
                                        label=f"{file.get('name') or path.name} (model patch)")
            self.loaded.append((kind, entry, params))
        self._detach: list[Callable[[], None]] = []

    def entries(self) -> list[Any]:
        return [entry for _k, entry, _p in self.loaded]

    def install(self) -> None:
        for kind, entry, params in self.loaded:
            for point, fn in kind.attach(entry.module, self.info, params).items():
                self._detach.append(patches.attach(point, fn))

    def restore(self) -> None:
        while self._detach:
            self._detach.pop()()


def _factory(info: Any, params: dict) -> AttachedPatches | None:
    items = [p for p in params.get("patches") or [] if float(p.get("strength", 1.0)) != 0.0]
    return AttachedPatches(info, items) if items else None


extensions.register_hook(HOOK_ID, _factory, title="Apply model patch")


def attached(descriptor: Mapping[str, Any]) -> list[dict[str, Any]]:
    for hook in extensions.hooks_of(dict(descriptor)):
        if hook.get("id") == HOOK_ID:
            return list(hook.get("patches") or [])
    return []


def with_patch(descriptor: dict[str, Any], file: Mapping[str, Any], kind: str, strength: float, **params: Any) -> dict[str, Any]:
    """A copy of `descriptor` with one more patch file on its `model_patch` hook."""
    items = [*attached(descriptor), {"file": dict(file), "kind": kind, "strength": float(strength), **params}]
    return extensions.with_hook(descriptor, HOOK_ID, patches=items)
