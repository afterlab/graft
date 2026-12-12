"""FLUX.1 ControlNet files: detection, config from the file (or its sibling `config.json`), descriptor and loader.

Layouts (contract control-media.md section 3; key prefixes `control_model.` / `controlnet.` optional):

- XLabs (`flux_xlabs`): reference block naming plus `input_hint_block.*` (the hint enters as pixels through
  eight convolutions) and `pos_embed_input`. Rebuilt as diffusers' `FluxControlNetModel` (FLUX transformer
  blocks, `input_hint_block` = `ControlNetConditioningEmbedding`, 2x2 hint patches) with the key map of
  `flux_keys`; the config comes from the tensor shapes (block counts, widths, guidance embedder).
- diffusers `FluxControlNetModel` (`flux_diffusers`): `controlnet_x_embedder` + `transformer_blocks.*`; the hint
  is a VAE latent packed like the sampled latent. Union releases with `controlnet_mode_embedder` take a mode
  (descriptor `modes` > 0); union releases without one read the map as it is. The config is the sibling
  `config.json` (JSON, never code) when it fits the file, else it is read from the shapes.

Every module is built on the meta device and filled from the file; a file tensor that maps nowhere, a module
tensor left unfilled or a shape that differs fails loudly with the list. dtypes: `bf16` (default), `fp16`,
`fp32`, and `fp8_e4m3fn` (linear weights stored in fp8, cast to bf16 per call; the rest bf16).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import leaxer as lx
import torch

from leaxer_control.loaders.controlnet import FP8, PREFIXES, Detected, _shape, _strip, file_hash, manager_key
from leaxer_control.loaders.flux_keys import map_xlabs, report
from leaxer_core.loading.meta import LoadError, assign_weights, empty_module
from leaxer_core.loading.quant import load_quantized
from leaxer_core.loading.state_dict import open_state_dict, read_header

LOADER = "leaxer_control.flux_controlnet"
FAMILY_XLABS, FAMILY_DIFFUSERS = "flux_xlabs", "flux_diffusers"
FLUX_FAMILIES = (FAMILY_XLABS, FAMILY_DIFFUSERS)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_INIT_KEYS = ("patch_size", "in_channels", "num_layers", "num_single_layers", "attention_head_dim", "num_attention_heads",
              "joint_attention_dim", "pooled_projection_dim", "guidance_embeds", "axes_dims_rope", "num_mode",
              "conditioning_embedding_channels")


def compute_name(dtype: str) -> str:
    """The dtype a FLUX ControlNet of descriptor dtype `dtype` computes in (fp8 storage computes in bf16)."""
    return dtype if dtype in DTYPES else "bf16"


def detect_flux_controlnet(shapes: Mapping[str, Any]) -> Detected | None:
    for prefix in ("", *PREFIXES):
        def has(key: str) -> bool:
            return prefix + key in shapes

        if has("input_hint_block.0.weight") and has("double_blocks.0.img_attn.qkv.weight") and has("controlnet_blocks.0.weight"):
            return Detected(FAMILY_XLABS, "xlabs", prefix)
        if has("controlnet_x_embedder.weight") and has("transformer_blocks.0.attn.to_q.weight"):
            return Detected(FAMILY_DIFFUSERS, "diffusers", prefix)
    return None


def _count(shapes: Mapping[str, Any], prefix: str) -> int:
    found = {int(m.group(1)) for k in shapes if (m := re.match(rf"{re.escape(prefix)}\.(\d+)\.", k))}
    return max(found) + 1 if found else 0


def _xlabs_config(shapes: Mapping[str, Any]) -> dict[str, Any]:
    hidden, in_channels = _shape(shapes, "img_in.weight")
    head = _shape(shapes, "double_blocks.0.img_attn.norm.query_norm.scale")[0]
    hint_convs = sorted(int(m.group(1)) for k in shapes if (m := re.match(r"input_hint_block\.(\d+)\.weight$", k)))
    return {"patch_size": 2, "in_channels": in_channels, "num_layers": _count(shapes, "double_blocks"),
            "num_single_layers": _count(shapes, "single_blocks"), "attention_head_dim": head, "num_attention_heads": hidden // head,
            "joint_attention_dim": _shape(shapes, "txt_in.weight")[1], "pooled_projection_dim": _shape(shapes, "vector_in.in_layer.weight")[1],
            "guidance_embeds": "guidance_in.in_layer.weight" in shapes, "axes_dims_rope": [16, 56, 56], "num_mode": None,
            "conditioning_embedding_channels": _shape(shapes, f"input_hint_block.{hint_convs[-1]}.weight")[0]}


def _diffusers_config(shapes: Mapping[str, Any]) -> dict[str, Any]:
    hidden, in_channels = _shape(shapes, "x_embedder.weight")
    head = _shape(shapes, "transformer_blocks.0.attn.norm_q.weight")[0]
    modes = _shape(shapes, "controlnet_mode_embedder.weight")
    hint = _shape(shapes, "input_hint_block.conv_out.weight")
    return {"patch_size": 2 if hint else 1, "in_channels": in_channels, "num_layers": _count(shapes, "transformer_blocks"),
            "num_single_layers": _count(shapes, "single_transformer_blocks"), "attention_head_dim": head,
            "num_attention_heads": hidden // head, "joint_attention_dim": _shape(shapes, "context_embedder.weight")[1],
            "pooled_projection_dim": _shape(shapes, "time_text_embed.text_embedder.linear_1.weight")[1],
            "guidance_embeds": "time_text_embed.guidance_embedder.linear_1.weight" in shapes, "axes_dims_rope": [16, 56, 56],
            "num_mode": modes[0] if modes else None, "conditioning_embedding_channels": hint[0] if hint else None}


def _expected(config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    from diffusers import FluxControlNetModel

    module = empty_module(lambda: FluxControlNetModel.from_config(config))
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def _meta(shapes: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    return {k: torch.empty(tuple(getattr(v, "shape", v)), device="meta") for k, v in shapes.items()}


def _mapped(state: Mapping[str, Any], family: str) -> tuple[dict[str, Any], list[str]]:
    if family != FAMILY_XLABS:
        return dict(state), []
    hidden = state["img_in.weight"].shape[0]
    mlp = state["double_blocks.0.img_mlp.0.weight"].shape[0]
    return map_xlabs(state, hidden, mlp)


def _check(name: str, config: dict[str, Any], mapped: Mapping[str, Any], unmatched: list[str]) -> None:
    problems = report(_expected(config), mapped, unmatched)
    if problems:
        shown = "; ".join(problems[:12]) + (f"; ... {len(problems) - 12} more" if len(problems) > 12 else "")
        count = f"{len(problems)} problem{'s' if len(problems) > 1 else ''}"
        raise lx.ModelLoadError(f"{name}: the FLUX ControlNet's tensors do not fill the module ({count}): {shown}")


def _sibling(path: Path) -> dict[str, Any] | None:
    sibling = path.with_name("config.json")
    if not sibling.is_file() or sibling.stat().st_size >= 1 << 20:
        return None
    try:
        raw = json.loads(sibling.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    return {k: raw[k] for k in _INIT_KEYS if isinstance(raw, dict) and k in raw} or None


def resolve_flux_config(path: Path, detected: Detected, shapes: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """`(config, source)` with source `sibling` or `shapes`; the config always fits the file (else an error)."""
    mapped, unmatched = _mapped(_meta(shapes), detected.family)
    if detected.family == FAMILY_DIFFUSERS and (cfg := _sibling(path)) is not None:
        if not report(_expected(cfg), mapped, unmatched):
            return cfg, "sibling"
    cfg = _xlabs_config(shapes) if detected.family == FAMILY_XLABS else _diffusers_config(shapes)
    _check(path.name, cfg, mapped, unmatched)
    return cfg, "shapes"


def flux_controlnet_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "auto", name: str | None = None) -> dict[str, Any]:
    """The descriptor of a FLUX.1 ControlNet file (header only; nothing is loaded)."""
    path = Path(path)
    dtype = "bf16" if dtype == "auto" else dtype
    if dtype not in (*DTYPES, FP8):
        raise lx.UserError(f"dtype must be auto, {', '.join(DTYPES)} or {FP8}; got {dtype!r}")
    header, _ = read_header(path)
    detected = detect_flux_controlnet(header)
    if detected is None:
        raise lx.UserError(f"{path.name} is not a FLUX.1 ControlNet (XLabs or diffusers layout)")
    shapes = _strip(header, detected.prefix)
    config, source = resolve_flux_config(path, detected, shapes)
    identity = file_hash(path, sha256)
    width = DTYPES[compute_name(dtype)].itemsize
    nbytes = sum(torch.Size(_shape(shapes, k)).numel() * (1 if dtype == FP8 and len(_shape(shapes, k)) == 2 else width) for k in shapes)
    return {
        "loader": LOADER,
        "key": manager_key(identity, dtype, LOADER),
        "arch": "flux1",
        "name": name or path.stem,
        "path": str(path),
        "file": {"sha256": identity, "path": str(path)},
        "dtype": dtype,
        "compute_dtype": compute_name(dtype),
        "bytes": nbytes,
        "family": detected.family,
        "layout": detected.layout,
        "prefix": detected.prefix,
        "config_source": source,
        "config": config,
        "modes": int(config.get("num_mode") or 0),
        "pixel_hint": config.get("conditioning_embedding_channels") is not None,
    }


@lx.model_loader(LOADER)
def load_flux_controlnet(descriptor: dict[str, Any]) -> torch.nn.Module:
    """Rebuild the FLUX ControlNet of a descriptor on the CPU in its dtype."""
    from diffusers import FluxControlNetModel

    name = descriptor.get("name", "FLUX ControlNet")
    state = _strip(open_state_dict(descriptor["path"]), descriptor.get("prefix", ""))
    mapped, unmatched = _mapped(state, descriptor["family"])
    config = descriptor["config"]
    _check(name, config, mapped, unmatched)
    module = empty_module(lambda: FluxControlNetModel.from_config(config))
    compute = DTYPES[descriptor.get("compute_dtype", "bf16")]
    try:
        if descriptor["dtype"] == FP8:
            load_quantized(module, mapped, device="cpu", compute_dtype=compute, storage=torch.float8_e4m3fn)
        else:
            assign_weights(module, mapped, device="cpu", dtype=compute)
    except LoadError as err:
        raise lx.ModelLoadError(f"{name}: {err}") from err
    return module.eval().requires_grad_(False)
