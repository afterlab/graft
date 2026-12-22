"""Direct3D-V3 stage checkpoints: the network's config from the tensor shapes, descriptors and the model loader.

A stage file is one sparse DiT (the release's `shape_transformers_<res>/model.safetensors`, float32, or Comfy-Org's single
files, bf16 for 1.1 and fp16 for 1.0). The three stages (512, 1024, 1536) have the same shapes, so the stage is the slot the
file is given in; their windows (resolution / 16 patches, shifted by half) and sampling defaults are the release's stage
configs, the same in 1.0 and 1.1. Widths, depth (22 blocks in 1.1, 17 in 1.0), heads (from the q/k norm gains) and the
pixel decoder's width (4 in 1.1, 8 in 1.0) come from the shapes. Keys may sit under `model.` or `model.model.`, as the
release's own loader accepts for a single file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.direct3d.dit import DitConfig, SparseDiT
from graft_core.toolkit.descriptors import auto_dtype, file_identity
from graft_core.toolkit.weights import LoadError, assign_weights, empty_module, open_state_dict, read_header

LOADER = "graft_3d.direct3d_v3"
ARCH = "direct3d_v3"
RESOLUTIONS = (512, 1024, 1536)
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# The release's stage configs (wushuang98/Direct3D-V3-1.1 and Direct3D-V3, shape_transformers_<res>/config.json).
STAGES = {res: {"window": res // 16, "shift": res // 32, "image_size": res, "level": 0.1 if res == 512 else 0.0, "steps": 15, "cfg": 4.0,
                "interval": (0.1, 0.9), "clamp": (-1.0, 1.0)} for res in RESOLUTIONS}
_MARK = "decoder.res_blocks.0.compact_proj.weight"
_PREFIXES = ("", "model.", "model.model.")


def _shape(header: dict[str, Any], key: str) -> tuple[int, ...]:
    return tuple(getattr(header[key], "shape", header[key]))


def _count(header: dict[str, Any], prefix: str) -> int:
    idx = {int(m.group(1)) for k in header if (m := re.match(re.escape(prefix) + r"(\d+)\.", k))}
    return max(idx) + 1 if idx else 0


def prefix_of(header: dict[str, Any]) -> str | None:
    return next((p for p in _PREFIXES if p + _MARK in header and p + "x_embedder.weight" in header), None)


def config_of(header: dict[str, Any]) -> DitConfig:
    """The network's config from a header without prefix."""
    hidden, patch_in = _shape(header, "x_embedder.weight")
    dec_hidden, in_ch = _shape(header, "decoder.input_proj.weight")
    patch = round((patch_in // in_ch) ** (1 / 3))
    if in_ch * patch**3 != patch_in:
        raise g.ModelLoadError(f"Direct3D-V3: the input layer takes {patch_in} values, not a cube of patches")
    head_dim = _shape(header, "blocks.0.attn1.q_norm.weight")[0] if "blocks.0.attn1.q_norm.weight" in header else 96
    depth = _count(header, "blocks.")
    cfg = DitConfig(hidden_size=hidden, context_dim=_shape(header, "blocks.0.attn2.to_k.weight")[1], depth=depth, num_heads=hidden // head_dim,
                    patch_size=patch, in_channels=in_ch, decoder_hidden_size=dec_hidden, num_decoder_blocks=_count(header, "decoder.res_blocks."),
                    qk_norm="blocks.0.attn1.q_norm.weight" in header, qkv_bias="blocks.0.attn1.to_q.bias" in header)
    skips = sorted(i for i in range(depth) if f"blocks.{i}.skip_linear.weight" in header)
    if skips != list(range(depth // 2 + 1, depth)):
        raise g.ModelLoadError(f"Direct3D-V3: skip connections on blocks {skips}, expected {depth // 2 + 1}..{depth - 1}")
    return cfg


def version_of(cfg: DitConfig) -> str:
    return {(22, 4): "1.1", (17, 8): "1.0"}.get((cfg.depth, cfg.decoder_hidden_size), "unknown")


def _named_stage(name: str) -> int | None:
    found = {int(m) for m in re.findall(r"(?<!\d)(512|1024|1536)(?!\d)", name)}
    return found.pop() if len(found) == 1 else None


def describe(path: Path, resolution: int, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    """The descriptor of one stage file given for `resolution` (header only; nothing is loaded)."""
    path = Path(path)
    if resolution not in RESOLUTIONS:
        raise g.UserError(f"a Direct3D-V3 stage is 512, 1024 or 1536, not {resolution}")
    header, _ = read_header(path)
    prefix = prefix_of(header)
    if prefix is None:
        raise g.ModelLoadError(f"{path.name} is not a Direct3D-V3 stage file (no pixel decoder and patch embedder)")
    shapes = {k[len(prefix):]: v for k, v in header.items() if k.startswith(prefix)}
    if any(k.endswith((".comfy_quant", ".weight_scale")) for k in shapes):
        raise g.Unsupported(f"{path.name} is a scaled int8 (convrot) checkpoint, which Graft does not load yet; use the bf16 file")
    named = _named_stage(path.name)
    if named is not None and named != resolution:
        raise g.UserError(f"{path.name} is named as the {named} stage but was given as the {resolution} one; the stages share their shapes, "
                          f"so give each file in its own slot")
    cfg = config_of(shapes)
    version = version_of(cfg)
    stored = {"F32": "fp32", "F16": "fp16", "BF16": "bf16"}.get(getattr(shapes["x_embedder.weight"], "dtype", "F32"), "fp32")
    # The release computes 1.1 in bf16 and 1.0 in fp16 (its model index); fp32 on a machine without CUDA.
    dtype = auto_dtype(dtype, DTYPES, gpu="fp16" if version == "1.0" else "bf16")
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in shapes.values()) * DTYPES[dtype].itemsize
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dtype, "stored": stored, "prefix": prefix,
            "resolution": resolution, "version": version, "config": cfg.to_json()}


def network(descriptor: dict[str, Any]) -> nn.Module:
    return empty_module(lambda: SparseDiT(DitConfig.from_json(descriptor["config"]), DTYPES[descriptor["dtype"]]))


@g.model_loader(LOADER)
def load_direct3d(descriptor: dict[str, Any]) -> nn.Module:
    module = network(descriptor)
    dtype = DTYPES[descriptor["dtype"]]
    prefix = descriptor.get("prefix", "")
    state = {k[len(prefix):]: v.to(dtype) if v.is_floating_point() else v
             for k, v in open_state_dict(descriptor["path"], prefixes=[prefix] if prefix else None).items()}
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'Direct3D-V3')} ({descriptor['resolution']}): {err}") from err
    return module.eval().requires_grad_(False)
