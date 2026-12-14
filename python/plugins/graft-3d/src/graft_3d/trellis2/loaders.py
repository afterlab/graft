"""TRELLIS.2 checkpoints: stage and config from the header (config from shapes), descriptors and the model loader.

A checkpoint is one of four stages: the sparse-structure flow (`ss_flow`, 8 -> 8 channels on a 16^3 grid), the shape and
texture structured-latent flows (`shape_flow` 32 -> 32, `tex_flow` 64 -> 32), and the sparse-structure decoder
(`ss_decoder`, 3-D convolutions). Widths, depths, heads (from the q/k RMS-norm gains) and channel counts come from the
tensor shapes; the release's sibling `<name>.json` is only read for what shapes cannot give (the sparse-structure grid
size, default 16) and must agree with the shapes. Weights load on the meta device and are assigned (safetensors only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn as nn

from graft_3d.trellis2.flow import FlowConfig, FlowTransformer, build
from graft_3d.trellis2.ss_vae import DecoderConfig, SparseStructureDecoder
from graft_core.family.descriptor import file_identity
from graft_core.loading.meta import LoadError, assign_weights, empty_module
from graft_core.loading.state_dict import open_state_dict, read_header

LOADER = "graft_3d.trellis2"
ARCH = "trellis2"
STAGES = ("ss_flow", "ss_decoder", "shape_flow", "tex_flow")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_NAMES = {"F32": "fp32", "F16": "fp16", "BF16": "bf16"}


def _shape(shapes: dict[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def _count(shapes: dict[str, Any], prefix: str) -> int:
    idx = {int(m.group(1)) for k in shapes if (m := re.match(re.escape(prefix) + r"(\d+)\.", k))}
    return max(idx) + 1 if idx else 0


def _sibling(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    cfg = Path(path).with_suffix(".json")
    if not cfg.is_file():
        return {}
    try:
        return dict(json.loads(cfg.read_text(encoding="utf-8")).get("args", {}))
    except (OSError, ValueError):
        return {}


def stage_of(shapes: dict[str, Any]) -> str | None:
    """Which TRELLIS.2 network a header holds, or None."""
    inp = _shape(shapes, "input_layer.weight")
    if inp is None:
        return None
    if len(inp) == 5 and "middle_block.0.conv1.weight" in shapes and _shape(shapes, "out_layer.2.weight"):
        return "ss_decoder"
    out = _shape(shapes, "out_layer.weight")
    if len(inp) != 2 or out is None or "t_embedder.mlp.0.weight" not in shapes or "blocks.0.cross_attn.to_kv.weight" not in shapes:
        return None
    if inp[1] == 8 and out[0] == 8:
        return "ss_flow"
    if inp[1] == out[0]:
        return "shape_flow"
    if inp[1] > out[0]:
        return "tex_flow"
    return None


def flow_config(shapes: dict[str, Any], stage: str, sibling: dict[str, Any] | None = None) -> FlowConfig:
    sibling = sibling or {}
    c, cin = _shape(shapes, "input_layer.weight")
    gamma = _shape(shapes, "blocks.0.self_attn.q_rms_norm.gamma")
    heads = gamma[0] if gamma else int(sibling.get("num_heads") or c // int(sibling.get("num_head_channels", 64)))
    if "pos_emb" in shapes or sibling.get("pe_mode", "rope") != "rope":
        raise g.Unsupported("this TRELLIS checkpoint uses absolute position embeddings; only the rotary (TRELLIS.2) flows are supported")
    cfg = FlowConfig(
        stage=stage, in_channels=cin, out_channels=_shape(shapes, "out_layer.weight")[0], model_channels=c,
        cond_channels=_shape(shapes, "blocks.0.cross_attn.to_kv.weight")[1], num_blocks=_count(shapes, "blocks."), num_heads=int(heads),
        mlp_hidden=_shape(shapes, "blocks.0.mlp.mlp.0.weight")[0], share_mod="blocks.0.modulation" in shapes,
        qk_rms_norm="blocks.0.self_attn.q_rms_norm.gamma" in shapes, qk_rms_norm_cross="blocks.0.cross_attn.q_rms_norm.gamma" in shapes,
        resolution=int(sibling.get("resolution", 16)) if stage == "ss_flow" else int(sibling.get("resolution", 32)),
    )
    for key, want in (("model_channels", cfg.model_channels), ("in_channels", cfg.in_channels), ("num_blocks", cfg.num_blocks)):
        if key in sibling and int(sibling[key]) != want:
            raise g.ModelLoadError(f"the sibling config says {key} = {sibling[key]}, the weights say {want}")
    return cfg


def decoder_config(shapes: dict[str, Any]) -> DecoderConfig:
    latent = _shape(shapes, "input_layer.weight")[1]
    out = _shape(shapes, "out_layer.2.weight")[0]
    middle = _count(shapes, "middle_block.")
    channels, per_level, run = [_shape(shapes, "input_layer.weight")[0]], [], 0
    for i in range(_count(shapes, "blocks.")):
        if f"blocks.{i}.conv1.weight" in shapes:
            run += 1
        elif (up := _shape(shapes, f"blocks.{i}.conv.weight")) is not None:
            per_level.append(run)
            run = 0
            channels.append(up[0] // 8)
    per_level.append(run)
    if len(set(per_level)) != 1:
        raise g.ModelLoadError(f"sparse-structure decoder: uneven residual blocks per level {per_level}")
    return DecoderConfig(latent_channels=latent, out_channels=out, channels=tuple(channels), num_res_blocks=per_level[0], num_res_blocks_middle=middle)


def stored_dtype(shapes: dict[str, Any], stage: str) -> str:
    """The storage dtype of the block weights (the release's compute dtype: bf16 flows, fp16 decoder)."""
    key = "blocks.0.mlp.mlp.0.weight" if stage != "ss_decoder" else "blocks.0.conv1.weight"
    info = shapes.get(key)
    return _NAMES.get(getattr(info, "dtype", "F32"), "fp32")


def describe(path: Path, *, ref: g.ModelFileRef | None = None, dtype: str = "auto") -> dict[str, Any]:
    """The descriptor of a TRELLIS.2 checkpoint (header only; nothing is loaded)."""
    header, _ = read_header(path)
    stage = stage_of(header)
    if stage is None:
        raise g.ModelLoadError(f"{path.name} is not a TRELLIS.2 checkpoint (sparse-structure flow or decoder, shape or texture flow)")
    if dtype == "auto":
        dtype = stored_dtype(header, stage) if torch.cuda.is_available() else "fp32"
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be auto or one of {list(DTYPES)}, got {dtype!r}")
    config = decoder_config(header).to_json() if stage == "ss_decoder" else flow_config(header, stage, _sibling(path)).to_json()
    identity = file_identity(ref, path) if ref is not None else str(path)
    nbytes = sum(torch.Size(t.shape).numel() for t in header.values()) * DTYPES[dtype].itemsize
    return {"loader": LOADER, "key": f"{LOADER}:{identity}:{dtype}", "arch": ARCH, "name": (ref.name if ref else None) or path.name,
            "bytes": nbytes, "path": str(path), "sha256": identity, "dtype": dtype, "stage": stage, "config": config}


def network(descriptor: dict[str, Any]) -> nn.Module:
    """The stage's module on the meta device."""
    dtype = DTYPES[descriptor["dtype"]]
    if descriptor["stage"] == "ss_decoder":
        return empty_module(lambda: SparseStructureDecoder(DecoderConfig.from_json(descriptor["config"]), dtype))
    return empty_module(lambda: build(FlowConfig.from_json(descriptor["config"]), dtype))


def low_precision_keys(module: nn.Module) -> set[str]:
    """Parameters the release keeps in the compute dtype: the linear and convolution layers of the transformer blocks
    (flows) or of the middle and level blocks (decoder); everything else (embedders, input and output layers, norms,
    modulation offsets, RMS gains) stays float32."""
    roots = ("blocks.",) if isinstance(module, FlowTransformer) else ("blocks.", "middle_block.")
    keys = set()
    for name, sub in module.named_modules():
        if isinstance(sub, (nn.Linear, nn.Conv3d)) and name.startswith(roots):
            keys.update(f"{name}.{p}" for p, _ in sub.named_parameters(recurse=False))
    return keys


@g.model_loader(LOADER)
def load_trellis2(descriptor: dict[str, Any]) -> nn.Module:
    module = network(descriptor)
    dtype = DTYPES[descriptor["dtype"]]
    low = low_precision_keys(module)
    state = {k: v.to(dtype if k in low else torch.float32) if v.is_floating_point() else v
             for k, v in open_state_dict(descriptor["path"]).items()}
    try:
        assign_weights(module, state, device="cpu")
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'TRELLIS.2')}: {err}") from err
    return module.eval().requires_grad_(False)
