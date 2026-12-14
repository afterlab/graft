"""IP-Adapter files: detection from tensor names, and the two model-manager entries one file becomes.

Families (contract control-media.md section 3):

- `sdxl_base`: `image_proj.proj.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs (ViT-H image embeds, 4 tokens);
- `sdxl_plus`: `image_proj.latents` + `image_proj.proj_in.weight` + `ip_adapter.1.to_k_ip.weight` with 2048 inputs
  (penultimate ViT-H hidden states through the resampler, 16 tokens; plus and plus-face share the layout);
- `sd15_base` / `sd15_plus`: the same two layouts with a cross-attention width of 768 (SD 1.x: ViT-H image embeds to 4 tokens for the
  base and light releases, the penultimate hidden states through a 12-head resampler to 16 tokens for plus and plus-face; the
  ViT-bigG release is the base layout with 1280-wide embeds); the full-face MLP release is not supported;
- `flux_xlabs` (FLUX.1, the XLabs v2 layout): `double_blocks.0.processor.ip_adapter_double_stream_k_proj.weight` +
  `ip_adapter_proj_model.proj.weight`. Verified from the release's shapes: the projection is the base `ImageProj`
  (`proj` 768 -> 16 x 4096 and `norm` 4096: ViT-L/14 image embeds to 16 tokens of the T5 width), and each of the 19
  double blocks has `ip_adapter_double_stream_k_proj` / `_v_proj` (4096 -> 3072, with biases) for the image stream.
  The release has no single-stream projections; a file with `single_blocks.*.processor.*` tensors is refused.

One file gives two entries with their own loaders, so each lives where it runs: the projection (`image_proj.*`, or
`ip_adapter_proj_model.*` for FLUX) runs in ApplyIPAdapter next to the vision encoder; the per-layer key/value
projections (`ip_adapter.<n>.to_k_ip` / `to_v_ip`, numbered as the reference releases number the UNet's attention
processors; FLUX: `double_blocks.<n>.processor.ip_adapter_double_stream_{k,v}_proj`, block n) are loaded by the
sampler extension with the network. Both are built on the meta device and assigned from safetensors (weights only).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import graft as g
import torch
from torch import nn

from graft_control.ipadapter.projection import build, config_from_shapes
from graft_control.loaders.controlnet import file_hash, manager_key
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

PROJ_LOADER = "graft_control.ip_adapter_proj"
LAYERS_LOADER = "graft_control.ip_adapter_layers"
SDXL_BASE, SDXL_PLUS, FLUX_XLABS = "sdxl_base", "sdxl_plus", "flux_xlabs"
SD15_BASE, SD15_PLUS = "sd15_base", "sd15_plus"
SDXL_FAMILIES = (SDXL_BASE, SDXL_PLUS)
SD15_FAMILIES = (SD15_BASE, SD15_PLUS)
PLUS_FAMILIES = (SDXL_PLUS, SD15_PLUS)
SDXL_CROSS, SD15_CROSS = 2048, 768
FLUX_DOUBLE = "double_blocks."
FLUX_K, FLUX_V = "ip_adapter_double_stream_k_proj", "ip_adapter_double_stream_v_proj"
# family -> (arch, projection key prefix)
LAYOUT = {SDXL_BASE: ("sdxl", "image_proj."), SDXL_PLUS: ("sdxl", "image_proj."), SD15_BASE: ("sd15", "image_proj."),
          SD15_PLUS: ("sd15", "image_proj."), FLUX_XLABS: ("flux1", "ip_adapter_proj_model.")}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def detect_ipadapter(shapes: Mapping[str, Any]) -> str | None:
    """The family of an IP-Adapter file from its tensor names and shapes, else None."""
    k = _shape(shapes, "ip_adapter.1.to_k_ip.weight")
    if k is not None and k[-1] in (SDXL_CROSS, SD15_CROSS):
        sdxl = k[-1] == SDXL_CROSS
        if "image_proj.latents" in shapes and "image_proj.proj_in.weight" in shapes:
            return SDXL_PLUS if sdxl else SD15_PLUS
        if "image_proj.proj.weight" in shapes:
            return SDXL_BASE if sdxl else SD15_BASE
    if f"{FLUX_DOUBLE}0.processor.{FLUX_K}.weight" in shapes and "ip_adapter_proj_model.proj.weight" in shapes:
        return FLUX_XLABS
    return None


class IpLayer(nn.Module):
    """The image key/value projections of one attention layer (FLUX releases carry biases, SDXL ones do not)."""

    def __init__(self, cross_dim: int, inner: int, bias: bool = False):
        super().__init__()
        self.to_k_ip = nn.Linear(cross_dim, inner, bias=bias)
        self.to_v_ip = nn.Linear(cross_dim, inner, bias=bias)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.to_k_ip(tokens), self.to_v_ip(tokens)


class IpLayers(nn.Module):
    """Every layer's projections in the release's layer order; `numbers[i]` is layer i's number in the file. A
    `ModuleList` of callable layers, so sequential offload moves one layer in at a time around its call."""

    def __init__(self, layers: list[list[Any]]):
        super().__init__()
        self.numbers = [int(row[0]) for row in layers]
        self.layers = nn.ModuleList(IpLayer(int(row[1]), int(row[2]), bool(row[3]) if len(row) > 3 else False) for row in layers)


def _layer_keys(family: str, n: int) -> tuple[str, str]:
    """The file's key prefixes (without `weight` / `bias`) of layer `n`'s key and value projections."""
    if family == FLUX_XLABS:
        return f"{FLUX_DOUBLE}{n}.processor.{FLUX_K}", f"{FLUX_DOUBLE}{n}.processor.{FLUX_V}"
    return f"ip_adapter.{n}.to_k_ip", f"ip_adapter.{n}.to_v_ip"


def _layer_table(shapes: Mapping[str, Any], family: str) -> list[list[int]]:
    """`[number, cross_dim, inner, bias]` per layer, ascending numbers (SDXL: processor order; FLUX: double block)."""
    if family == FLUX_XLABS:
        single = sorted(k for k in shapes if k.startswith("single_blocks.") and ".processor." in k)
        if single:
            raise g.Unsupported(f"this FLUX IP-Adapter has single-stream projections ({single[0]}, ...); only the XLabs double-stream "
                                 "layout is supported")
        numbers = sorted({int(k.split(".")[1]) for k in shapes if k.startswith(FLUX_DOUBLE) and k.endswith(f"{FLUX_K}.weight")})
    else:
        numbers = sorted({int(k.split(".")[1]) for k in shapes if k.startswith("ip_adapter.") and k.endswith(".to_k_ip.weight")})
    table = []
    for n in numbers:
        k, v = _layer_keys(family, n)
        inner, cross = _shape(shapes, f"{k}.weight")
        if _shape(shapes, f"{v}.weight") != (inner, cross):
            raise g.UserError(f"IP-Adapter layer {n}: the value projection does not match the key projection")
        bias = _shape(shapes, f"{k}.bias") is not None
        if bias and (_shape(shapes, f"{k}.bias") != (inner,) or _shape(shapes, f"{v}.bias") != (inner,)):
            raise g.UserError(f"IP-Adapter layer {n}: projection biases of the wrong size")
        table.append([n, cross, inner, int(bias)])
    return table


def ipadapter_descriptors(path: str | Path, *, sha256: str | None = None, dtype: str | None = None, proj_dtype: str | None = None,
                          name: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """`(projection, layers)` descriptors of an IP-Adapter file (header only; nothing is loaded). `dtype` is the
    layers' (the network's compute dtype; default fp16 for SDXL, bf16 for FLUX), `proj_dtype` the projection's (where
    the node runs; default `dtype`)."""
    path = Path(path)
    header, _ = read_header(path)
    family = detect_ipadapter(header)
    if family is None:
        raise g.UserError(f"{path.name} is not an IP-Adapter file (SDXL or SD 1.x base / plus, or FLUX XLabs layout)")
    dtype = dtype or ("bf16" if family == FLUX_XLABS else "fp16")
    proj_dtype = proj_dtype or dtype
    for d in (dtype, proj_dtype):
        if d not in DTYPES:
            raise g.UserError(f"IP-Adapter dtype must be one of {list(DTYPES)}, got {d!r}")
    arch, prefix = LAYOUT[family]
    shapes = {k[len(prefix):]: tuple(v.shape) for k, v in header.items() if k.startswith(prefix)}
    kind = "plus" if family in PLUS_FAMILIES else "base"
    identity = file_hash(path, sha256)
    common = {"arch": arch, "name": name or path.stem, "path": str(path), "file": {"sha256": identity, "path": str(path)},
              "family": family}
    proj = {**common, "loader": PROJ_LOADER, "key": manager_key(identity, proj_dtype, PROJ_LOADER), "dtype": proj_dtype, "kind": kind,
            "bytes": sum(torch.Size(s).numel() for s in shapes.values()) * DTYPES[proj_dtype].itemsize,
            "config": config_from_shapes(shapes, kind)}
    table = _layer_table(header, family)
    if not table:
        raise g.UserError(f"{path.name} has no IP-Adapter attention layers")
    cfg = proj["config"]
    layers = {**common, "loader": LAYERS_LOADER, "key": manager_key(identity, dtype, LAYERS_LOADER), "dtype": dtype,
              "token_dim": int(cfg.get("cross_dim") or cfg.get("output_dim")),
              "bytes": sum(2 * (c + b) * i for _, c, i, b in table) * DTYPES[dtype].itemsize, "config": {"layers": table}}
    return proj, layers


def _assign(module: nn.Module, state: dict[str, torch.Tensor], descriptor: dict[str, Any], what: str) -> nn.Module:
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'IP-Adapter')} ({what}): {err}") from err
    return module.eval().requires_grad_(False)


@g.model_loader(PROJ_LOADER)
def load_ip_projection(descriptor: dict[str, Any]) -> nn.Module:
    """The image projection of an IP-Adapter descriptor (`ImageProj` or `Resampler`) on the CPU."""
    module = empty_module(lambda: build(descriptor["kind"], descriptor["config"]))
    prefix = LAYOUT[descriptor.get("family", SDXL_BASE)][1]
    state = {k[len(prefix):]: v for k, v in open_state_dict(descriptor["path"]).items() if k.startswith(prefix)}
    return _assign(module, state, descriptor, "image projection")


@g.model_loader(LAYERS_LOADER)
def load_ip_layers(descriptor: dict[str, Any]) -> IpLayers:
    """The per-layer image key/value projections of an IP-Adapter descriptor on the CPU."""
    module = empty_module(lambda: IpLayers(descriptor["config"]["layers"]))
    family = descriptor.get("family", SDXL_BASE)
    names = {}
    for i, n in enumerate(module.numbers):
        k, v = _layer_keys(family, n)
        names.update({k: f"layers.{i}.to_k_ip", v: f"layers.{i}.to_v_ip"})
    state = {}
    for key, tensor in open_state_dict(descriptor["path"]).items():
        stem, _, leaf = key.rpartition(".")
        if stem in names:
            state[f"{names[stem]}.{leaf}"] = tensor
        elif key.startswith(("ip_adapter.", FLUX_DOUBLE)):
            state[key] = tensor  # unexpected: assign_weights names it
    return _assign(module, state, descriptor, "attention layers")
