"""SDXL ControlNet files: detection from tensor names, config resolution, descriptor and loader.

Layouts (contract control-media.md section 3; key prefixes `control_model.` / `controlnet.` optional):

- SD 1.x (v1.1 release set and v1.0): the same two layouts without the SDXL pooled-text embedding, with a cross-attention
  width of 768 (`family sd15`); one single-type model per control type, no union;
- diffusers `ControlNetModel`: `controlnet_cond_embedding.conv_in.weight` + `add_embedding.linear_1.weight`
  with 2816 inputs (SDXL's pooled text + size embeddings);
- diffusers `ControlNetUnionModel`: the same plus `task_embedding` or `control_add_embedding.linear_1.weight`;
- LDM (original `cldm` naming): `input_hint_block.0.weight` + `zero_convs.0.0.weight` + `label_emb.0.0.weight`,
  converted to diffusers names with diffusers' own `convert_controlnet_checkpoint`.

The config is the sibling `config.json` (read as JSON, never as code) when its shapes fit the file, else a
vendored SDXL config (`configs/`) with the parts that vary between releases (transformer depth per block,
hint-embedding widths, number of union control types) read from the tensor shapes. Modules are built on
the meta device and the file's tensors assigned (`load_state_dict(assign=True)`), so nothing is
initialised twice and a mismatch fails loudly. Only safetensors files are read.

dtypes: `fp16` (default), `bf16`, `fp32`, and `fp8_e4m3fn`: linear weights stored in fp8 and cast to fp16 on
every call (`graft_core.loading.quant.CastLinear`), everything else in fp16.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import graft as g
import torch
from blake3 import blake3

from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, load_quantized, open_state_dict, read_header

LOADER = "graft_control.sdxl_controlnet"
PREFIXES = ("control_model.", "controlnet.")
FAMILY_SDXL, FAMILY_UNION, FAMILY_SD15 = "sdxl", "sdxl_union", "sd15"
SDXL_ADM_DIM = 2816
SD15_CROSS = 768
SD2_CROSS = 1024  # SD 2.x (OpenCLIP text): recognised to refuse it by name
SD15_ATTN2 = {"diffusers": "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight",
              "ldm": "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"}
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
FP8 = "fp8_e4m3fn"
CHOICES = ("auto", *DTYPES, FP8)


# Stays: fp8 storage (not a `dtype` label) computes in fp16, where `torch_dtype` raises.
def compute_dtype(dtype: str) -> torch.dtype:
    """The dtype a ControlNet of descriptor dtype `dtype` computes in (fp8 storage computes in fp16)."""
    return DTYPES.get(dtype, torch.float16)


def _nbytes(shapes: Mapping[str, Any], dtype: str) -> int:
    """Weight bytes in the descriptor's storage: under fp8 the 2-D `.weight` tensors (the linears) take one byte."""
    total = 0
    for k in shapes:
        s = torch.Size(_shape(shapes, k) or ())
        small = dtype == FP8 and len(s) == 2 and k.endswith(".weight")
        total += s.numel() * (1 if small else compute_dtype(dtype).itemsize)
    return total


@dataclass(frozen=True)
class Detected:
    family: str  # sdxl | sdxl_union | sd15
    layout: str  # diffusers | ldm
    prefix: str  # stripped before loading ("" when none)


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    if s is None:
        return None
    return tuple(getattr(s, "shape", s))


def is_sd2_controlnet(shapes: Mapping[str, Any]) -> bool:
    """Whether the tensors are an SD 2.x ControlNet: an SD-layout ControlNet whose cross attention takes 1024 inputs."""
    for prefix in ("", *PREFIXES):
        for layout, probe in (("diffusers", "controlnet_cond_embedding.conv_in.weight"), ("ldm", "input_hint_block.0.weight")):
            cross = _shape(shapes, prefix + SD15_ATTN2[layout])
            if prefix + probe in shapes and cross is not None and cross[-1] == SD2_CROSS:
                return True
    return False


def detect_controlnet(shapes: Mapping[str, Any]) -> Detected | None:
    """The family and layout of an SDXL ControlNet from its tensor names and shapes, else None."""
    for prefix in ("", *PREFIXES):
        def has(key: str) -> bool:
            return prefix + key in shapes

        adm = _shape(shapes, prefix + "add_embedding.linear_1.weight")
        if has("controlnet_cond_embedding.conv_in.weight") and adm is not None and adm[-1] == SDXL_ADM_DIM:
            union = has("task_embedding") or has("control_add_embedding.linear_1.weight")
            return Detected(FAMILY_UNION if union else FAMILY_SDXL, "diffusers", prefix)
        label = _shape(shapes, prefix + "label_emb.0.0.weight")
        if has("input_hint_block.0.weight") and has("zero_convs.0.0.weight") and label is not None and label[-1] == SDXL_ADM_DIM:
            union = has("task_embedding") or has("control_add_embedding.0.weight")
            return Detected(FAMILY_UNION if union else FAMILY_SDXL, "ldm", prefix)
        if adm is None and label is None:
            for layout, probe in (("diffusers", "controlnet_cond_embedding.conv_in.weight"), ("ldm", "input_hint_block.0.weight")):
                cross = _shape(shapes, prefix + SD15_ATTN2[layout])
                if has(probe) and cross is not None and cross[-1] == SD15_CROSS and (layout == "diffusers" or has("zero_convs.0.0.weight")):
                    return Detected(FAMILY_SD15, layout, prefix)
    return None


@cache
def _vendored(name: str) -> dict[str, Any]:
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def arch_of(family: str) -> str:
    return "sd15" if family == FAMILY_SD15 else "sdxl"


def _model_class(family: str):
    from diffusers import ControlNetModel, ControlNetUnionModel

    return ControlNetUnionModel if family == FAMILY_UNION else ControlNetModel


def _init_keys(family: str) -> set[str]:
    import inspect

    return set(inspect.signature(_model_class(family).__init__).parameters) - {"self"}


def _infer(base: dict[str, Any], shapes: Mapping[str, Any], family: str) -> dict[str, Any]:
    """The vendored config with the release-specific parts read from diffusers-named tensor shapes."""
    cfg = copy.deepcopy(base)
    depth = []
    for i in range(len(cfg["down_block_types"])):
        blocks = {int(m.group(1)) for k in shapes if (m := re.match(rf"down_blocks\.{i}\.attentions\.0\.transformer_blocks\.(\d+)\.", k))}
        depth.append(max(blocks) + 1 if blocks else 1)
    cfg["transformer_layers_per_block"] = depth
    if family == FAMILY_SD15 and (proj := _shape(shapes, "down_blocks.0.attentions.0.proj_in.weight")) is not None:
        cfg["use_linear_projection"] = len(proj) == 2  # the v1.x releases use 1x1 convolutions, some re-saves linear layers
    widths, j = [], 0
    while (s := _shape(shapes, f"controlnet_cond_embedding.blocks.{j}.weight")) is not None:
        if j % 2 == 1:  # every second conv changes the width (diffusers ControlNetConditioningEmbedding)
            widths.append(s[0])
        j += 1
    conv_in = _shape(shapes, "controlnet_cond_embedding.conv_in.weight")
    if conv_in is not None:
        cfg["conditioning_embedding_out_channels"] = [conv_in[0], *widths]
        cfg["conditioning_channels"] = conv_in[1]
    if family == FAMILY_UNION and (task := _shape(shapes, "task_embedding")) is not None:
        cfg["num_control_type"] = task[0]
    return cfg


def _fits(config: dict[str, Any], family: str, shapes: Mapping[str, Any]) -> bool:
    """Every tensor of a meta-built module has the file's shape (and no name is missing on either side)."""
    try:
        module = empty_module(lambda: _model_class(family).from_config(config))
    except (TypeError, ValueError):
        return False
    expected = {k: tuple(v.shape) for k, v in module.state_dict().items()}
    return expected.keys() == shapes.keys() and all(expected[k] == _shape(shapes, k) for k in expected)


def resolve_config(path: Path, detected: Detected, shapes: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """`(config, source)` for diffusers-named `shapes`; source is `sibling` or `vendored`."""
    keys = _init_keys(detected.family)
    sibling = path.with_name("config.json")
    if sibling.is_file() and sibling.stat().st_size < 1 << 20:
        try:
            raw = json.loads(sibling.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            raw = None
        if isinstance(raw, dict):
            cfg = {k: v for k, v in raw.items() if k in keys}
            if detected.family == FAMILY_UNION and (task := _shape(shapes, "task_embedding")) is not None:
                cfg["num_control_type"] = task[0]  # some union releases ship a single-type config
            if _fits(cfg, detected.family, shapes):
                return cfg, "sibling"
    cfg = _infer(_vendored(_vendored_name(detected.family)), shapes, detected.family)
    if not _fits(cfg, detected.family, shapes):
        raise g.ModelLoadError(f"{path.name}: a {arch_of(detected.family).upper()} ControlNet whose tensors fit neither its config.json "
                               "nor the vendored config")
    return cfg, "vendored"


def _vendored_name(family: str) -> str:
    return {FAMILY_UNION: "sdxl_union.json", FAMILY_SD15: "sd15_controlnet.json"}.get(family, "sdxl_controlnet.json")


def _strip(state: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    if not prefix:
        return dict(state)
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def _converted(state: dict[str, Any], layout: str, family: str) -> dict[str, Any]:
    if layout != "ldm":
        return state
    from diffusers.loaders.single_file_utils import DIFFUSERS_TO_LDM_MAPPING, convert_controlnet_checkpoint

    base = _vendored(_vendored_name(family))
    out = convert_controlnet_checkpoint(state, base)
    # The converter leaves out SDXL's pooled-text/size embedding MLP (label_emb); map it with diffusers' own table.
    for new, old in DIFFUSERS_TO_LDM_MAPPING["controlnet"]["addition_embed_type"].items():
        if new not in out and old in state:
            out[new] = state[old]
    return out


def file_hash(path: Path, sha256: str | None) -> str:
    """The registry's content hash when known, else a cheap identity of path, size and modification time."""
    if sha256:
        return sha256
    st = path.stat()
    return blake3(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()


def manager_key(identity: str, dtype: str, loader: str = LOADER) -> str:
    """Model-manager key: blake3 over (loader, file hash, dtype)."""
    return blake3("\0".join((loader, identity, dtype)).encode()).hexdigest()


def controlnet_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "auto", name: str | None = None) -> dict[str, Any]:
    """The descriptor of an SDXL ControlNet file (header only; nothing is loaded)."""
    path = Path(path)
    dtype = "fp16" if dtype == "auto" else dtype
    if dtype not in CHOICES:
        raise g.UserError(f"dtype must be one of {', '.join(CHOICES)}; got {dtype!r}")
    header, _ = read_header(path)
    detected = detect_controlnet(header)
    if detected is None:
        raise g.UserError(f"{path.name} is not an SDXL or SD 1.x ControlNet (diffusers, union or LDM layout)")
    shapes = _strip(header, detected.prefix)
    if detected.layout == "ldm":
        shapes = {k: tuple(v.shape) for k, v in _converted(_meta_tensors(shapes), "ldm", detected.family).items() if v is not None}
    config, source = resolve_config(path, detected, shapes)
    identity = file_hash(path, sha256)
    return {
        "loader": LOADER,
        "key": manager_key(identity, dtype),
        "arch": arch_of(detected.family),
        "name": name or path.stem,
        "path": str(path),
        "file": {"sha256": identity, "path": str(path)},
        "dtype": dtype,
        "bytes": _nbytes(shapes, dtype),
        "family": detected.family,
        "layout": detected.layout,
        "prefix": detected.prefix,
        "config_source": source,
        "config": config,
    }


def _meta_tensors(shapes: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Shape-only stand-ins so the LDM converter can run on a header."""
    return {k: torch.empty(tuple(getattr(v, "shape", v)), device="meta") for k, v in shapes.items()}


@g.model_loader(LOADER)
def load_controlnet(descriptor: dict[str, Any]) -> torch.nn.Module:
    """Rebuild the ControlNet of a descriptor on the CPU in its dtype."""
    family, config = descriptor["family"], descriptor["config"]
    state = _strip(open_state_dict(descriptor["path"]), descriptor.get("prefix", ""))
    state = {k: v for k, v in _converted(state, descriptor.get("layout", "diffusers"), family).items() if v is not None}
    module = empty_module(lambda: _model_class(family).from_config(config))
    try:
        if descriptor["dtype"] == FP8:
            load_quantized(module, state, device="cpu", compute_dtype=torch.float16, storage=torch.float8_e4m3fn)
        else:
            assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'ControlNet')}: {err}") from err
    return module.eval().requires_grad_(False)
