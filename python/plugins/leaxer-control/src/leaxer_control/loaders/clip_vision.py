"""CLIP vision encoders in the Hugging Face layout (`CLIPVisionModelWithProjection`, or a full `CLIPModel` file
whose text tower is skipped): detection from tensor names, config, descriptor and loader.

Rule (contract control-media.md section 3): `vision_model.encoder.layers.0.self_attn.q_proj.weight` +
`visual_projection.weight`; the subtype follows the hidden size (1280 ViT-H, 1024 ViT-L, 1664 ViT-g, 768 ViT-B).
The config is the sibling `config.json` read as JSON (a vision config, or a full CLIP config whose
`vision_config` is taken) when its shapes fit the file; otherwise it is derived from the tensor shapes (width,
depth, MLP width, patch and image size, projection width) plus the head count and activation of the known
releases. The module is built on the meta device and the file's tensors are assigned (weights only, no code,
no network). Only safetensors files are read.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import leaxer as lx
import torch

from leaxer_control.loaders.controlnet import file_hash, manager_key
from leaxer_core.loading.meta import LoadError, assign_weights, empty_module
from leaxer_core.loading.state_dict import open_state_dict, read_header

LOADER = "leaxer_control.clip_vision"
Q_KEY = "vision_model.encoder.layers.0.self_attn.q_proj.weight"
PROJ_KEY = "visual_projection.weight"
# hidden size -> (subtype, attention heads, activation) of the released ViT-H/14, ViT-L/14, ViT-bigG/14, ViT-B
KNOWN = {1280: ("vit_h", 16, "gelu"), 1024: ("vit_l", 16, "quick_gelu"), 1664: ("vit_g", 16, "gelu"), 768: ("vit_b", 12, "quick_gelu")}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
SKIPPED = ("text_model.", "text_projection.", "logit_scale")  # the text tower of a full CLIP file
OPTIONAL = ("vision_model.embeddings.position_ids",)  # a buffer some releases store and others do not


def _shape(shapes: Mapping[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def detect_clip_vision(shapes: Mapping[str, Any]) -> str | None:
    """The subtype (`vit_h`, `vit_l`, `vit_g`, `vit_b` or `vit` for another width) of a CLIP vision file, else None."""
    q = _shape(shapes, Q_KEY)
    if q is None or PROJ_KEY not in shapes:
        return None
    return KNOWN.get(q[-1], ("vit",))[0]


def _derived(shapes: Mapping[str, Any]) -> dict[str, Any]:
    hidden = _shape(shapes, Q_KEY)[-1]
    patch = _shape(shapes, "vision_model.embeddings.patch_embedding.weight")
    positions = _shape(shapes, "vision_model.embeddings.position_embedding.weight")
    if patch is None or positions is None:
        raise lx.UserError("this CLIP vision file has no patch or position embedding")
    grid = round((positions[0] - 1) ** 0.5)
    depth = 1 + max(int(k.split(".")[3]) for k in shapes if k.startswith("vision_model.encoder.layers."))
    _, heads, act = KNOWN.get(hidden, ("vit", max(1, hidden // 64), "gelu"))
    return {"model_type": "clip_vision_model", "hidden_size": hidden, "num_hidden_layers": depth, "num_attention_heads": heads,
            "intermediate_size": _shape(shapes, "vision_model.encoder.layers.0.mlp.fc1.weight")[0], "patch_size": patch[-1],
            "image_size": grid * patch[-1], "projection_dim": _shape(shapes, PROJ_KEY)[0], "hidden_act": act,
            "layer_norm_eps": 1e-5, "num_channels": patch[1]}


def _sibling(path: Path) -> dict[str, Any] | None:
    cfg = path.parent / "config.json"
    if not cfg.is_file():
        return None
    raw = json.loads(cfg.read_text(encoding="utf-8"))
    if isinstance(raw.get("vision_config"), dict):
        raw = {**raw["vision_config"], "projection_dim": raw.get("projection_dim", raw["vision_config"].get("projection_dim"))}
    return raw


def resolve_config(path: Path, shapes: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    """The vision config and where it came from (`config.json` when its shapes fit, else `shapes`)."""
    derived = _derived(shapes)
    sibling = _sibling(path)
    checked = ("hidden_size", "num_hidden_layers", "intermediate_size", "patch_size", "image_size", "projection_dim")
    if sibling and all(sibling.get(k) == derived[k] for k in checked):
        keep = {k: sibling[k] for k in (*checked, "num_attention_heads", "hidden_act", "layer_norm_eps", "num_channels") if k in sibling}
        return {**derived, **keep}, "config.json"
    return derived, "shapes"


def clip_vision_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "fp16", name: str | None = None) -> dict[str, Any]:
    """The descriptor of a CLIP vision file (header only; nothing is loaded)."""
    path = Path(path)
    if dtype not in DTYPES:
        raise lx.UserError(f"CLIP vision dtype must be one of {list(DTYPES)}, got {dtype!r}")
    header, _ = read_header(path)
    subtype = detect_clip_vision(header)
    if subtype is None:
        raise lx.UserError(f"{path.name} is not a CLIP vision encoder in the Hugging Face layout (vision_model.* + visual_projection)")
    config, source = resolve_config(path, header)
    vision = [k for k in header if not k.startswith(SKIPPED)]
    nbytes = sum(torch.Size(header[k].shape).numel() for k in vision) * DTYPES[dtype].itemsize
    identity = file_hash(path, sha256)
    return {"loader": LOADER, "key": manager_key(identity, dtype, LOADER), "arch": "clip_vision", "name": name or path.stem,
            "path": str(path), "file": {"sha256": identity, "path": str(path)}, "dtype": dtype, "bytes": nbytes,
            "subtype": subtype, "config_source": source, "config": config}


@lx.model_loader(LOADER)
def load_clip_vision(descriptor: dict[str, Any]) -> torch.nn.Module:
    """Rebuild the vision tower of a descriptor on the CPU in its dtype (SDPA attention)."""
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    config = CLIPVisionConfig(**descriptor["config"])
    config._attn_implementation = "sdpa"
    module = empty_module(lambda: CLIPVisionModelWithProjection(config))
    state = {k: v for k, v in open_state_dict(descriptor["path"]).items() if not k.startswith(SKIPPED)}
    try:
        assign_weights(module, state, device="cpu", dtype=DTYPES[descriptor["dtype"]], allow_missing=OPTIONAL, ignore_unexpected=OPTIONAL)
    except LoadError as err:
        raise lx.ModelLoadError(f"{descriptor.get('name', 'CLIP vision')}: {err}") from err
    return module.eval().requires_grad_(False)
