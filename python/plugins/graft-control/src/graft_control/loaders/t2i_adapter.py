"""T2I-Adapter files (SD 1.x full adapters): detection from tensor names, conversion to diffusers' names, descriptor and loader.

An adapter turns a control map into four feature maps (320, 640, 1280 and 1280 channels at 1/8, 1/16, 1/32 and 1/64 of
the image) that are added to the UNet's down blocks (`down_intrablock_additional_residuals`), once per map, not per step.

Layouts:

- original (the TencentARC releases and their single-file copies): `conv_in.weight`, `body.<2 * stage + block>.block1` /
  `block2` and, on the first block of stages 1-3, `body.<2 * stage>.in_conv`;
- diffusers `T2IAdapter` (`adapter_type="full_adapter"`): the same tensors as `adapter.conv_in` and
  `adapter.body.<stage>.{in_conv, resnets.<block>.{block1, block2}}`.

The input width of `conv_in` (64 x the map's channels) gives the map: 3 channels (colour maps) or 1 (sketch and canny
maps, fed the luminance of the hint). Light adapters, SDXL adapters (16 x 16 unshuffle) and style adapters are refused
with a message. Safetensors files are read as they are; the releases' pickles (`.bin` / `.pth` / `.pt`, the registry lists
them from a `t2i_adapter` folder) are read weights-only (`torch.load(weights_only=True)`: tensors only, no code runs).
Modules are built on the meta device and assigned from the file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_control.loaders.controlnet import file_hash, manager_key
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_control.t2i_adapter"
FAMILY = "t2i_adapter"
CHANNELS = [320, 640, 1280, 1280]
BLOCKS = 2
UNSHUFFLE = 8
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
PICKLES = (".bin", ".pth", ".pt")
_BODY = re.compile(r"^body\.(\d+)\.(block1|block2|in_conv)\.(weight|bias)$")


@dataclass(frozen=True)
class DetectedAdapter:
    layout: str  # original | diffusers
    in_channels: int  # of the control map: 1 or 3


def is_pickle(path: str | Path) -> bool:
    return Path(path).suffix.lower() in PICKLES


def read_pickle(path: str | Path) -> dict[str, torch.Tensor]:
    """A pickled state dict, weights only (tensors and plain containers; anything else refuses to unpickle)."""
    path = Path(path)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # the legacy (non-zip) format cannot be memory-mapped
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:  # noqa: BLE001  (an unpickling refusal: not a plain state dict)
        raise g.UserError(f"{path.name}: not a plain state dict ({type(err).__name__}: {str(err).splitlines()[0][:200]})") from err
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise g.UserError(f"{path.name}: not a state dict of named tensors")
    return state


def file_shapes(path: str | Path) -> dict[str, tuple[int, ...]]:
    """Tensor shapes of a T2I-Adapter file: the safetensors header, or a pickle's tensors (weights-only, memory-mapped)."""
    if is_pickle(path):
        return {k: tuple(v.shape) for k, v in read_pickle(path).items()}
    header, _ = read_header(path)
    return {k: tuple(v.shape) for k, v in header.items()}


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def detect_t2i_adapter(shapes: Mapping[str, Any]) -> DetectedAdapter | None:
    """The layout and map channels of an SD 1.x full T2I-Adapter file from its tensor names and shapes, else None."""
    for layout, prefix in (("original", ""), ("diffusers", "adapter.")):
        conv = _shape(shapes, prefix + "conv_in.weight")
        first = _shape(shapes, prefix + ("body.0.block1.weight" if layout == "original" else "body.0.resnets.0.block1.weight"))
        if conv is None or first is None or conv[0] != CHANNELS[0] or len(conv) != 4:
            continue
        per, rest = divmod(conv[1], UNSHUFFLE * UNSHUFFLE)
        if rest == 0 and per in (1, 3):
            return DetectedAdapter(layout, per)
    return None


def refusal(shapes: Mapping[str, Any]) -> str | None:
    """Why a file that looks like some other T2I-Adapter is not loaded, or None when it does not look like one."""
    conv = _shape(shapes, "conv_in.weight") or _shape(shapes, "adapter.conv_in.weight")
    if conv is None:
        return None
    if any(k.startswith(("body.0.body.", "adapter.body.0.body.")) for k in shapes):
        return "a light T2I-Adapter (only the full adapter layout of the SD 1.x releases is supported)"
    if len(conv) == 4 and conv[1] % 768 == 0 and any(k.startswith(("body.", "adapter.body.")) for k in shapes):
        return "an SDXL T2I-Adapter (only the SD 1.x adapters, 8x unshuffle, are supported)"
    return None


def convert_original(state: Mapping[str, Any]) -> dict[str, Any]:
    """An original-layout state dict under diffusers' names; keys this layout does not have are kept as they are, so
    the weight assignment names them as unexpected."""
    out: dict[str, Any] = {}
    for key, tensor in state.items():
        m = _BODY.match(key)
        if key.startswith("conv_in."):
            out["adapter." + key] = tensor
        elif m is None:
            out[key] = tensor
        else:
            stage, block = divmod(int(m.group(1)), BLOCKS)
            if m.group(2) == "in_conv":
                new = f"adapter.body.{stage}.in_conv.{m.group(3)}" if block == 0 else key
            else:
                new = f"adapter.body.{stage}.resnets.{block}.{m.group(2)}.{m.group(3)}"
            out[new] = tensor
    return out


def build(in_channels: int) -> torch.nn.Module:
    from diffusers import T2IAdapter

    return T2IAdapter(in_channels=in_channels, channels=CHANNELS, num_res_blocks=BLOCKS, downscale_factor=UNSHUFFLE,
                      adapter_type="full_adapter")


def _expected(in_channels: int) -> dict[str, tuple[int, ...]]:
    return {k: tuple(v.shape) for k, v in empty_module(lambda: build(in_channels)).state_dict().items()}


def t2i_adapter_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "auto", name: str | None = None) -> dict[str, Any]:
    """The descriptor of an SD 1.x T2I-Adapter file (header only; nothing is loaded)."""
    path = Path(path)
    dtype = "fp16" if dtype in ("auto", "fp8_e4m3fn") else dtype  # a small network: fp8 storage is not offered
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {', '.join(DTYPES)}; got {dtype!r}")
    shapes = file_shapes(path)
    detected = detect_t2i_adapter(shapes)
    if detected is None:
        why = refusal(shapes)
        raise g.UserError(f"{path.name} is {why}" if why else f"{path.name} is not an SD 1.x T2I-Adapter")
    named = shapes if detected.layout == "diffusers" else {k: tuple(v.shape) for k, v in convert_original(
        {k: torch.empty(s, device="meta") for k, s in shapes.items()}).items()}
    expected = _expected(detected.in_channels)
    if named != expected:
        missing, extra = sorted(expected.keys() - named.keys()), sorted(named.keys() - expected.keys())
        wrong = sorted(k for k in expected.keys() & named.keys() if expected[k] != named[k])
        raise g.UserError(f"{path.name}: the T2I-Adapter tensors do not fit the full adapter layout "
                          f"(missing {missing[:3]}, unexpected {extra[:3]}, wrong shape {wrong[:3]})")
    identity = file_hash(path, sha256)
    nbytes = sum(torch.Size(s).numel() for s in named.values()) * DTYPES[dtype].itemsize
    return {"loader": LOADER, "key": manager_key(identity, dtype, LOADER), "arch": "sd15", "name": name or path.stem, "path": str(path),
            "file": {"sha256": identity, "path": str(path)}, "dtype": dtype, "bytes": nbytes, "family": FAMILY,
            "layout": detected.layout, "config": {"in_channels": detected.in_channels}}


@g.model_loader(LOADER)
def load_t2i_adapter(descriptor: dict[str, Any]) -> torch.nn.Module:
    """Rebuild the adapter of a descriptor on the CPU in its dtype."""
    path = descriptor["path"]
    state = read_pickle(path) if is_pickle(path) else dict(open_state_dict(path))
    if descriptor.get("layout") == "original":
        state = convert_original(state)
    module = empty_module(lambda: build(int(descriptor["config"]["in_channels"])))
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'T2I-Adapter')}: {err}") from err
    return module.eval().requires_grad_(False)
