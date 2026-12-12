"""IP-Adapter files: detection from tensor names, and the two model-manager entries one file becomes.

Families (contract control-media.md section 3):

- `sdxl_base`: `image_proj.proj.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs (ViT-H image embeds, 4 tokens);
- `sdxl_plus`: `image_proj.latents` + `image_proj.proj_in.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs
  (penultimate ViT-H hidden states through the resampler, 16 tokens; plus and plus-face share the layout);
- `flux_xlabs`: `double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight` + `ip_adapter_proj_model.*` (detected
  here so the node can name it; built by the FLUX adapter path).

One file gives two entries with their own loaders, so each lives where it runs: the projection (`image_proj.*`)
runs in ApplyIPAdapter next to the vision encoder; the per-layer key/value projections (`ip_adapter.<n>.to_k_ip` /
`to_v_ip`, numbered as the reference releases number the UNet's attention processors) are loaded by the
sampler extension with the UNet. Both are built on the meta device and assigned from safetensors (weights only).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import leaxer as lx
import torch
from torch import nn

from leaxer_control.ipadapter.projection import build, config_from_shapes
from leaxer_control.loaders.controlnet import file_hash, manager_key
from leaxer_core.loading.meta import LoadError, assign_weights, empty_module
from leaxer_core.loading.state_dict import open_state_dict, read_header

PROJ_LOADER = "leaxer_control.ip_adapter_proj"
LAYERS_LOADER = "leaxer_control.ip_adapter_layers"
SDXL_BASE, SDXL_PLUS, FLUX_XLABS = "sdxl_base", "sdxl_plus", "flux_xlabs"
SDXL_FAMILIES = (SDXL_BASE, SDXL_PLUS)
SDXL_CROSS = 2048
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def detect_ipadapter(shapes: Mapping[str, Any]) -> str | None:
    """The family of an IP-Adapter file from its tensor names and shapes, else None."""
    k = _shape(shapes, "ip_adapter.1.to_k_ip.weight")
    if k is not None and k[-1] == SDXL_CROSS:
        if "image_proj.latents" in shapes and "image_proj.proj_in.weight" in shapes:
            return SDXL_PLUS
        if "image_proj.proj.weight" in shapes:
            return SDXL_BASE
    if "double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight" in shapes and any(
            s.startswith("ip_adapter_proj_model.") for s in shapes):
        return FLUX_XLABS
    return None


class IpLayer(nn.Module):
    """The image key/value projections of one cross-attention layer."""

    def __init__(self, cross_dim: int, inner: int):
        super().__init__()
        self.to_k_ip = nn.Linear(cross_dim, inner, bias=False)
        self.to_v_ip = nn.Linear(cross_dim, inner, bias=False)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.to_k_ip(tokens), self.to_v_ip(tokens)


class IpLayers(nn.Module):
    """Every layer's projections in the release's layer order; `numbers[i]` is layer i's number in the file. A
    `ModuleList` of callable layers, so sequential offload moves one layer in at a time around its call."""

    def __init__(self, layers: list[list[Any]]):
        super().__init__()
        self.numbers = [int(n) for n, _, _ in layers]
        self.layers = nn.ModuleList(IpLayer(cross, inner) for _, cross, inner in layers)


def _layer_table(shapes: Mapping[str, Any]) -> list[list[int]]:
    numbers = sorted({int(k.split(".")[1]) for k in shapes if k.startswith("ip_adapter.") and k.endswith(".to_k_ip.weight")})
    table = []
    for n in numbers:
        inner, cross = _shape(shapes, f"ip_adapter.{n}.to_k_ip.weight")
        if _shape(shapes, f"ip_adapter.{n}.to_v_ip.weight") != (inner, cross):
            raise lx.UserError(f"IP-Adapter layer {n}: to_v_ip does not match to_k_ip")
        table.append([n, cross, inner])
    return table


def ipadapter_descriptors(path: str | Path, *, sha256: str | None = None, dtype: str = "fp16", proj_dtype: str | None = None,
                          name: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(projection, layers)` descriptors of an SDXL IP-Adapter file (header only; nothing is loaded). `dtype` is the
    layers' (the UNet's compute dtype), `proj_dtype` the projection's (where the node runs; default `dtype`)."""
    path = Path(path)
    proj_dtype = proj_dtype or dtype
    for d in (dtype, proj_dtype):
        if d not in DTYPES:
            raise lx.UserError(f"IP-Adapter dtype must be one of {list(DTYPES)}, got {d!r}")
    header, _ = read_header(path)
    family = detect_ipadapter(header)
    if family is None:
        raise lx.UserError(f"{path.name} is not an IP-Adapter file (SDXL base / plus or FLUX XLabs layout)")
    if family not in SDXL_FAMILIES:
        raise lx.Unsupported(f"{path.name} is a {family} IP-Adapter; this node build applies the SDXL families {list(SDXL_FAMILIES)}")
    shapes = {k[len("image_proj."):]: tuple(v.shape) for k, v in header.items() if k.startswith("image_proj.")}
    kind = "base" if family == SDXL_BASE else "plus"
    identity = file_hash(path, sha256)
    common = {"arch": "sdxl", "name": name or path.stem, "path": str(path), "file": {"sha256": identity, "path": str(path)},
              "family": family}
    proj = {**common, "loader": PROJ_LOADER, "key": manager_key(identity, proj_dtype, PROJ_LOADER), "dtype": proj_dtype, "kind": kind,
            "bytes": sum(torch.Size(s).numel() for s in shapes.values()) * DTYPES[proj_dtype].itemsize,
            "config": config_from_shapes(shapes, kind)}
    table = _layer_table(header)
    layers = {**common, "loader": LAYERS_LOADER, "key": manager_key(identity, dtype, LAYERS_LOADER), "dtype": dtype,
              "bytes": sum(2 * c * i for _, c, i in table) * DTYPES[dtype].itemsize, "config": {"layers": table}}
    return proj, layers


def _assign(module: nn.Module, state: dict[str, torch.Tensor], descriptor: dict[str, Any], what: str) -> nn.Module:
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise lx.ModelLoadError(f"{descriptor.get('name', 'IP-Adapter')} ({what}): {err}") from err
    return module.eval().requires_grad_(False)


@lx.model_loader(PROJ_LOADER)
def load_ip_projection(descriptor: dict[str, Any]) -> nn.Module:
    """The image projection of an IP-Adapter descriptor (`ImageProj` or `Resampler`) on the CPU."""
    module = empty_module(lambda: build(descriptor["kind"], descriptor["config"]))
    state = {k[len("image_proj."):]: v for k, v in open_state_dict(descriptor["path"]).items() if k.startswith("image_proj.")}
    return _assign(module, state, descriptor, "image projection")


@lx.model_loader(LAYERS_LOADER)
def load_ip_layers(descriptor: dict[str, Any]) -> IpLayers:
    """The per-layer image key/value projections of an IP-Adapter descriptor on the CPU."""
    module = empty_module(lambda: IpLayers(descriptor["config"]["layers"]))
    position = {n: i for i, n in enumerate(module.numbers)}
    state = {}
    for k, v in open_state_dict(descriptor["path"]).items():
        if k.startswith("ip_adapter."):
            _, number, rest = k.split(".", 2)
            state[f"layers.{position.get(int(number), number)}.{rest}"] = v
    return _assign(module, state, descriptor, "attention layers")
