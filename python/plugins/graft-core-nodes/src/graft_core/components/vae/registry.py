"""VAE registry: how `LoadVAE`, `VAEEncode` and `VAEDecode` find the code for a VAE file, so a VAE family registers
from its own folder and the nodes never name it (docs/contracts/families.md).

`register_vae(id, detect=, load=, encode=, decode=, layout=)`:

- `detect(shapes)` gets the file's tensor shapes (VAE prefix stripped) and returns the descriptor fields of a match
  (`arch`, `latent_channels`, `can_encode`, `label`, anything the loader needs) or None; it may raise `ValueError` with
  the reason a near miss is not supported (shown when no VAE matches).
- `load` is the `@g.model_loader` id that rebuilds the module from the descriptor.
- `encode(module, pixels, *, tile, overlap, check)` / `decode(module, samples, *, tile, overlap, check)`: pixels
  `[B, 3, H, W]` (video VAEs `[B, 3, F, H, W]`) in 0..1 <-> model-space latents. The Wan family also takes
  `memory_mode` (the share of free memory its tile planner uses; `graft_core.video.tiling`).
- `layout(arch)` the latent layout of what it encodes (`graft_core.family.LatentLayout`), or None for the family's.
- `tile` the tile side in pixels of a VAE that always works in tiles (MiniMax H3), and the largest one it decodes
  cleanly: `VAEDecode` counts memory for one such tile and never picks another size for it.
- `workspace(shape, module)` the bytes a decode of such a latent needs beside the weights, for a VAE whose finished frames weigh more
  than the tile in work (a video VAE that keeps the clip on the device until the last frame).

A descriptor names its VAE with `"vae": <id>`; one without it is the KL autoencoder (`"kl"`, registered here). The
built-in VAEs of `BUILTINS` (the Wan family: `"wan21"`, `"qwen21"`, `"wan22"`) are imported on the first lookup.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from graft_core import owners
from graft_core.family.registry import LatentLayout

DEFAULT = "kl"


class VaeEncode(Protocol):
    """Pixels to the latents the model samples. `tile`: a tile side in pixels, or None for the whole picture; call `check` between tiles: it
    raises when the user cancels."""

    def __call__(self, module: Any, pixels: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable[[], None] | None = None) -> torch.Tensor: ...


class VaeDecode(Protocol):
    """Latents to pixels; the arguments as in `VaeEncode`."""

    def __call__(self, module: Any, samples: torch.Tensor, *, tile: int | None = None, overlap: int = 0, check: Callable[[], None] | None = None) -> torch.Tensor: ...


@dataclass(frozen=True)
class VaeEntry:
    """A registered VAE: the arguments of `register_vae`."""

    id: str
    detect: Callable[[dict[str, tuple[int, ...]]], dict[str, Any] | None]
    load: str
    encode: VaeEncode
    decode: VaeDecode
    layout: Callable[[str], LatentLayout] | None = None
    tile: int | None = None
    workspace: Callable[[tuple[int, ...], Any], int] | None = None  # (latent shape, module) -> bytes a decode needs beside the weights
    reads: str | None = None  # the VAE whose files this one reads, in a latent space of its own (Load VAE with the family set)
    one_at_a_time: bool = False  # decodes one picture of a batch after the other, so a batch needs the room of one


_lock = threading.RLock()
_vaes: dict[str, VaeEntry] = {}


def register_vae(id: str, *, detect: Callable[[dict[str, tuple[int, ...]]], dict[str, Any] | None], load: str, encode: VaeEncode,
                 decode: VaeDecode, layout: Callable[[str], LatentLayout] | None = None, tile: int | None = None,
                 workspace: Callable[[tuple[int, ...], Any], int] | None = None, reads: str | None = None,
                 one_at_a_time: bool = False) -> VaeEntry:
    """Register a VAE at import, so Load VAE recognises its files and the VAE nodes run it. `id` starts with your plugin's or your
    package's name.

    - `detect(shapes)`: the descriptor fields of a file with these tensor shapes (`arch`, `latent_channels`, `can_encode`, `label`,
      what the loader needs), None for another kind of file, `ValueError` with the reason for a near miss;
    - `load`: the `@graft.model_loader` name that rebuilds the module;
    - `encode(module, pixels, *, tile, overlap, check)` and `decode(module, samples, *, tile, overlap, check)`: pixels `[B, 3, H, W]`
      (video `[B, 3, F, H, W]`, audio `[B, C, S]`) in 0..1 to and from the latents the model samples;
    - `layout(arch)`: the layout of its latents (default: the family's);
    - `tile`: the tile side in pixels of a VAE that always works in tiles;
    - `one_at_a_time`: `decode` works on one picture of a batch after the other, so `VAEDecode` plans the room of one;
    - `workspace(shape, module)`: the bytes a decode of such a latent needs beside the weights;
    - `reads`: the id of the VAE whose files this one loads (`detect` then claims none): a family that names this VAE gets
      such a file in this VAE's latent space when Load VAE has the family set."""
    entry = VaeEntry(id=id, detect=detect, load=load, encode=encode, decode=decode, layout=layout, tile=tile, workspace=workspace,
                     reads=reads, one_at_a_time=one_at_a_time)
    with _lock:
        known = _vaes.get(id)
        owners.claim("VAE", id, same=known == entry)
        if known is not None and known != entry:
            raise ValueError(f"VAE {id!r} is registered twice")
        _vaes[id] = entry
    return entry


def vaes() -> list[VaeEntry]:
    """Every registered VAE in registration order (the KL autoencoder first)."""
    _load_builtins()
    with _lock:
        return list(_vaes.values())


def vae_for(descriptor: dict[str, Any]) -> VaeEntry:
    """The VAE entry a descriptor names (`"vae"`, default `"kl"`); with `"seamless"` in it, one that takes the picture as a tile."""
    _load_builtins()
    name = str(descriptor.get("vae") or DEFAULT)
    with _lock:
        entry = _vaes.get(name)
    if entry is None:
        raise LookupError(f"no VAE {name!r} is registered")
    if descriptor.get("seamless"):
        from graft_core.seamless.vae import wrapping

        return wrapping(entry, descriptor)
    return entry


_builtins_loaded = False


def _load_builtins() -> None:
    """Import every sibling module of this package once (each registers its VAE and loader at import), so a new VAE
    family is one new file here."""
    global _builtins_loaded
    if _builtins_loaded:
        return
    import importlib
    import pkgutil

    from graft_core.components import vae as package

    _builtins_loaded = True
    for info in pkgutil.iter_modules(package.__path__):
        if info.name != "registry":
            importlib.import_module(f"{package.__name__}.{info.name}")


def detect(shapes: dict[str, tuple[int, ...]]) -> tuple[VaeEntry, dict[str, Any]]:
    """The first registered VAE whose `detect` claims these shapes, and its descriptor fields. Raises ValueError with
    the last near-miss reason (the most specific VAE's; the KL autoencoder's is first) when none does."""
    reasons = []
    # The KL autoencoder claims any LDM-layout file, so the specific VAEs are asked first.
    for entry in sorted(vaes(), key=lambda e: e.id == DEFAULT):
        try:
            found = entry.detect(shapes)
        except ValueError as err:
            reasons.append(str(err))
            continue
        if found is not None:
            return entry, found
    raise ValueError(reasons[-1] if reasons else "no registered VAE recognises this file")


def _kl_detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    from graft_core.loading.vae import vae_layout

    layout = vae_layout(shapes)  # VaeLayoutError is a ValueError
    return {"arch": "flux1" if layout.latent_channels == 16 else "sdxl", "can_encode": layout.encoder,
            "latent_channels": layout.latent_channels, "label": layout.kind}


def _kl_encode(module, pixels, *, tile=None, overlap=0, check=None):
    from graft_core.loading import vae as kl

    return kl.encode(module, pixels, tile=tile, overlap=overlap, check=check)


def _kl_decode(module, samples, *, tile=None, overlap=0, check=None):
    from graft_core.loading import vae as kl

    return kl.decode(module, samples, tile=tile, overlap=overlap, check=check)


register_vae(DEFAULT, detect=_kl_detect, load="graft_core.kl_vae", encode=_kl_encode, decode=_kl_decode, one_at_a_time=True)
_load_builtins()  # last: the sibling modules import this one, and a loader must be registered wherever a descriptor is loaded
