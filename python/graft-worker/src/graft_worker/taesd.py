"""Tiny AutoEncoder decoders (TAESD, TAESDXL, TAEF1, TAEF2 by madebyollin, MIT) as preview decoders.

Only the decoder half is needed for previews. The network is the published one: a clamp, a stack of
three-conv residual blocks and three 2x nearest upsamples (8x in total). Weights are looked up in the
model folders (`graft.model_folders()`: the folder itself and `vae_approx/`, which may be a link) as `<name>.safetensors` or
`<name>_decoder.pth` with the names `taesd`, `taesdxl`, `taef1`, `taef2`; the latent channel count is read
from the first convolution, so a file for the wrong family is refused and the preview falls back to the
linear map. Nothing is downloaded here.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import graft as g

log = logging.getLogger("graft.preview")

# Architecture id (dotted ancestors resolve, flux1.dev -> flux1) -> weight name.
FAMILY_WEIGHTS = {"sd15": "taesd", "sd": "taesd", "sdxl": "taesdxl", "flux1": "taef1", "zimage": "taef1", "flux2": "taef2"}
# The TAEs were trained on raw VAE latents; the sampler's latents carry the family's scale and shift
# (raw = x / scale + shift). SD-family TAEs expect the usual scaled latents, so they need none.
LATENT_SCALE = {"flux1": (0.3611, 0.1159), "zimage": (0.3611, 0.1159)}
SUFFIXES = (".safetensors", "_decoder.safetensors", "_decoder.pth", ".pth")
# The SDXL decoder tints unfinished steps violet: the x0 of an early step is a blur far from the pictures it was trained
# on, and its colours drift (the published network does the same: ours matches it to 1e-8). For these families the colour
# of the first part of a run comes from the linear map, the detail stays the decoder's; a finished run is the decoder alone.
RECOLOUR = {"sdxl"}
RECOLOUR_FROM, RECOLOUR_TO = 0.4, 0.85  # share of the run: all linear-map colour until the first, none from the second
RECOLOUR_CELL = 32  # picture pixels (4 latent cells): the scale at which the colour is taken over

_cache: dict[tuple[str, str], Any] = {}
_missing: dict[str, list[Path]] = {}  # weight name -> the folders it was looked for in, so a miss is logged once per set of folders
failed: set[str] = set()  # weight names whose file could not be used


def _build(torch: Any, channels: int) -> Any:
    nn = torch.nn

    class Clamp(nn.Module):
        def forward(self, x: Any) -> Any:
            return torch.tanh(x / 3) * 3

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            conv = lambda: nn.Conv2d(64, 64, 3, padding=1)  # noqa: E731
            self.conv = nn.Sequential(conv(), nn.ReLU(), conv(), nn.ReLU(), conv())
            self.fuse = nn.ReLU()

        def forward(self, x: Any) -> Any:
            return self.fuse(self.conv(x) + x)

    layers: list[Any] = [Clamp(), nn.Conv2d(channels, 64, 3, padding=1), nn.ReLU()]
    for _ in range(3):
        layers += [Block(), Block(), Block(), nn.Upsample(scale_factor=2), nn.Conv2d(64, 64, 3, padding=1, bias=False)]
    layers += [Block(), nn.Conv2d(64, 3, 3, padding=1)]
    return nn.Sequential(*layers)


def _search_dirs() -> list[Path]:
    return [d for root in g.model_folders() for d in (root / "vae_approx", root)]


def find_weights(name: str, dirs: list[Path] | None = None) -> Path | None:
    for d in dirs if dirs is not None else _search_dirs():
        for suffix in SUFFIXES:
            if (d / (name + suffix)).is_file():
                return d / (name + suffix)
    return None


def _decoder_state(state: dict[str, Any]) -> dict[str, Any]:
    """The decoder half under the reference's keys. diffusers' AutoencoderTiny files (`taef1.safetensors`) name the
    layers `decoder.layers.N` and keep the clamp out of the list, so the reference's layer N + 1 is theirs N."""
    if "1.weight" in state or "decoder.layers.0.weight" not in state:
        return state
    return {f"{int(n) + 1}.{rest}": v for k, v in state.items() if k.startswith("decoder.layers.") for n, _, rest in [k[15:].partition(".")]}


def _load_state(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return _decoder_state(load_file(str(path)))
    import torch

    return _decoder_state(torch.load(path, map_location="cpu", weights_only=True))


def decoder_for(torch: Any, name: str, device: Any, path: Path | None = None) -> Any | None:
    """The decoder module for weight `name` on `device`, or None (logged once) when no file is found."""
    key = (name, str(device))
    if key in _cache:
        return _cache[key]
    path = path or find_weights(name)
    if path is None:
        if _missing.get(name) != (dirs := _search_dirs()):
            _missing[name] = dirs
            log.warning("no %s weights found in the model folders (vae_approx/): previews use the linear map", name)
        return None
    state = _load_state(path)
    if "1.weight" not in state:
        raise ValueError(f"{path.name} is not a TAESD decoder (no 1.weight)")
    net = _build(torch, int(state["1.weight"].shape[1]))
    net.load_state_dict({k: v for k, v in state.items() if k in net.state_dict()})  # strict: a missing key raises
    net = net.eval().requires_grad_(False).to(device)
    _cache[key] = net
    return net


def colour_share(arch: str | None, progress: float) -> float:
    """How much of the colour comes from the linear map (0..1) at `progress` (0..1) of a run; 0 for families that do not need it."""
    while arch:
        if arch in RECOLOUR:
            return min(1.0, max(0.0, (RECOLOUR_TO - progress) / (RECOLOUR_TO - RECOLOUR_FROM)))
        arch = arch.rpartition(".")[0]
    return 0.0


def recolour(torch: Any, rgb: Any, colour: Any, share: float) -> Any:
    """`rgb` [H, W, 3] with the low frequencies moved `share` of the way to `colour` [h, w, 3] (one pixel per latent cell,
    H = 8h): the correction is the difference of both averaged over cells of RECOLOUR_CELL pixels, spread smoothly, so the
    decoder's detail is untouched."""
    F = torch.nn.functional
    x, c = rgb.permute(2, 0, 1)[None], colour.permute(2, 0, 1)[None].to(rgb)
    k = x.shape[-1] // c.shape[-1]
    diff = F.avg_pool2d(c, max(1, RECOLOUR_CELL // k), ceil_mode=True) - F.avg_pool2d(x, RECOLOUR_CELL, ceil_mode=True)
    diff = F.interpolate(diff, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return (x + share * diff)[0].permute(1, 2, 0).clamp(0, 1)


def decode(torch: Any, net: Any, samples: Any, arch: str | None, colour: Any = None, share: float = 0.0) -> Any:
    """[B, C, h, w] latent -> float32 [h*8, w*8, 3] in 0..1 for the first batch item. `colour` (the linear map's picture of
    the same latent) and `share` move the low frequencies towards it, see `recolour`."""
    scale = None
    a = arch
    while a and scale is None:
        scale = LATENT_SCALE.get(a)
        a = a.rpartition(".")[0]
    x = samples[0:1].detach().float().to(next(net.parameters()).device)
    if scale is not None:
        x = x / scale[0] + scale[1]
    with torch.inference_mode():
        y = net(x)
        out = y[0].movedim(0, -1).clamp(0, 1)
        if colour is not None and share > 0.0:
            out = recolour(torch, out, colour, share)
    return out.cpu()


def weight_name(arch: str | None) -> str | None:
    while arch:
        if arch in FAMILY_WEIGHTS:
            return FAMILY_WEIGHTS[arch]
        arch = arch.rpartition(".")[0]
    return None
