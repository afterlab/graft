"""Z-Image diffusion-model files: header-only facts (layout, variant, storage) and the loader.

Single files come in the original layout (Comfy-Org split files, community bf16 / fp8 exports, GGUF `lumina2`, int8 /
ConvRot, nvfp4), optionally under `model.diffusion_model.` / `diffusion_model.`, or in diffusers naming (split
`to_q/to_k/to_v`, `to_out.0`, `norm_q/norm_k`, `all_x_embedder.2-1`, `all_final_layer.2-1`); the latter are renamed and
their q/k/v rows concatenated on load (plain float weights only). Turbo and Base have identical shapes: the variant
comes from the file name or its metadata ("base" names Base; anything else is Turbo), or from the loader's choice.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from graft_core.families.zimage.config import PREFIXES, ZImageConfig, config_from_shapes

PROBE = "x_pad_token"
_DIFFUSERS = (
    (re.compile(r"\.attention\.to_out\.0\."), ".attention.out."),
    (re.compile(r"\.attention\.norm_q\."), ".attention.q_norm."),
    (re.compile(r"\.attention\.norm_k\."), ".attention.k_norm."),
    (re.compile(r"^all_x_embedder\.2-1\."), "x_embedder."),
    (re.compile(r"^all_final_layer\.2-1\."), "final_layer."),
)
_SPLIT = re.compile(r"^(.*\.attention)\.to_([qkv])\.weight$")
_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32",
            "I8": "int8", "U8": "uint8"}


class NotZImage(ValueError):
    """The file is not a Z-Image diffusion model."""


@dataclass(frozen=True)
class ZImageFileInfo:
    config: ZImageConfig
    layout: str  # "original" | "diffusers"
    prefix: str
    storage: str  # dominant format of the block weights
    variant: str  # "turbo" | "base" (from the name or metadata)
    omni: bool = False  # SigLIP image embedder present (Omni / Edit releases)


def strip(table: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    for prefix in PREFIXES:
        if any(k.startswith(prefix + PROBE) or k == prefix + PROBE for k in table):
            return {k[len(prefix):]: v for k, v in table.items() if k.startswith(prefix)}, prefix
    return dict(table), ""


def _shape(v: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in (v.shape if hasattr(v, "shape") else v))


def original_shapes(shapes: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Shapes under original names (diffusers names renamed, split q/k/v counted as one fused weight)."""
    out: dict[str, tuple[int, ...]] = {}
    for key, shape in shapes.items():
        m = _SPLIT.match(key)
        if m:
            fused = f"{m.group(1)}.qkv.weight"
            rows = out.get(fused, (0, shape[1]))[0] + shape[0]
            out[fused] = (rows, shape[1])
            continue
        out[_rename(key)] = tuple(shape)
    return out


def _rename(key: str) -> str:
    for pattern, repl in _DIFFUSERS:
        key = pattern.sub(repl, key)
    return key


# The official Base files carry no variant word (z_image_bf16, z_image_int8_convrot, z-image-Q4_K_M); Turbo files say turbo.
_OFFICIAL_BASE = re.compile(r"^z_?image(_(bf16|fp16|fp32|fp8\w*|int8\w*|nvfp4|mxfp8|q\d\w*|f16|f32))*$")


def variant_of(name: str, metadata: Mapping[str, Any] | None = None) -> str:
    """turbo when the name or metadata says turbo (or distill), base when it says base or is an official Base file name;
    other names (community fine-tunes, mostly of Turbo) are taken as Turbo."""
    stem = Path(name).stem.lower().replace("-", "_")
    texts = [stem, *(str(v).lower() for v in (metadata or {}).values() if isinstance(v, str) and len(v) < 256)]
    low = " ".join(texts)
    if "turbo" in low or "distill" in low:
        return "turbo"
    if re.search(r"(^|[^a-z])base([^a-z]|$)", low) or _OFFICIAL_BASE.match(stem):
        return "base"
    return "turbo"


def inspect(path: str | Path) -> ZImageFileInfo:
    """Header-only facts; refuses anything that is not a Z-Image DiT."""
    from graft_core.loading.state_dict import read_header

    tensors, metadata = read_header(path)
    table, prefix = strip({k: v.shape for k, v in tensors.items()})
    if PROBE not in table or "cap_pad_token" not in table:
        raise NotZImage(f"{Path(path).name}: no x_pad_token / cap_pad_token: not a Z-Image diffusion model")
    layout = "diffusers" if any(k.endswith(".attention.to_q.weight") for k in table) else "original"
    shapes = original_shapes({k: _shape(v) for k, v in table.items()}) if layout == "diffusers" else {k: _shape(v) for k, v in table.items()}
    try:
        cfg = config_from_shapes(shapes)
    except KeyError as err:
        raise NotZImage(f"{Path(path).name}: missing {err} (not a Z-Image layout this loader reads)") from err
    if cfg.head_dim * cfg.heads != cfg.dim or cfg.head_dim % 8:
        raise NotZImage(f"{Path(path).name}: {cfg.dim}-wide model with {cfg.head_dim}-wide heads is not a Z-Image shape")
    weights = Counter(_FORMATS.get(info.dtype, info.dtype) for k, info in tensors.items()
                      if k.startswith(prefix + "layers.") and k.endswith(".weight") and len(info.shape) == 2)
    storage = weights.most_common(1)[0][0] if weights else "unknown"
    if storage in ("int8", "uint8"):  # a quantised layout: name it by the format the quant reader detects
        try:
            from graft_core.components.quant import detect_scheme, read_layer_configs
            from graft_core.components.quant.detect import SKIPPED_SUFFIXES

            configs = read_layer_configs(path)[0] if any(k.endswith(SKIPPED_SUFFIXES) for k in tensors) else {}
            fmts = Counter(s.fmt for k, s in detect_scheme(tensors, metadata, configs=configs).items()
                           if k.startswith(prefix + "layers.") and k.endswith(".weight") and len(tensors[k].shape) == 2)
            storage = fmts.most_common(1)[0][0] if fmts else storage
        except Exception:  # noqa: BLE001 - the label only; loading reports the real error
            pass
    omni = any(k.startswith("siglip_embedder.") for k in table)
    return ZImageFileInfo(cfg, layout, prefix, storage, variant_of(Path(path).name, metadata), omni)


def convert_diffusers(state: dict[str, Any]) -> dict[str, Any]:
    """Diffusers names -> original names; split q/k/v weights concatenated (plain tensors only)."""
    out: dict[str, Any] = {}
    split: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        m = _SPLIT.match(key)
        if m:
            split.setdefault(m.group(1), {})[m.group(2)] = value
            continue
        out[_rename(key)] = value
    for base, parts in split.items():
        if set(parts) != {"q", "k", "v"}:
            raise NotZImage(f"{base}: split attention weights are incomplete ({sorted(parts)})")
        if not all(isinstance(parts[p], torch.Tensor) and parts[p].is_floating_point() and type(parts[p]) is torch.Tensor
                   for p in "qkv"):
            raise NotZImage(f"{base}: quantised split q/k/v weights cannot be fused; use a file in the original layout")
        out[f"{base}.qkv.weight"] = torch.cat([parts["q"], parts["k"], parts["v"]], dim=0)
    return out


def load_network(path: str | Path, *, device: str | torch.device = "cpu", compute_dtype: torch.dtype = torch.bfloat16,
                 storage: torch.dtype | None = None):
    """Build the DiT on meta from the file's shapes and assign its weights keeping their storage format (int8 / ConvRot,
    nvfp4, scaled fp8, ... as QuantLinear, GGUF blocks quantised, fp8 cast per call). Returns `(model, info, report)`."""
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized
    from graft_core.families.zimage.network import ZImageDiT
    from graft_core.loading.meta import empty_module

    info = inspect(path)
    if info.omni:
        raise NotZImage(f"{Path(path).name}: Z-Image Omni / Edit files (SigLIP image embedder) are not supported")
    state, _ = strip(read_quant_state(path))
    if info.layout == "diffusers":
        state = convert_diffusers(state)
    model = empty_module(lambda: ZImageDiT(info.config))
    report = load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=storage)
    return model.eval().requires_grad_(False), info, report
