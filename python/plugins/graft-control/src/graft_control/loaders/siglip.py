"""Image encoders for style and reference models: SigLIP (so400m-patch14-384, 729 tokens) and the other CLIP / SigLIP /
SigLIP2 vision towers the core text package builds (`graft_core.text.api.load_image_encoder`, T2). This module is only the
loader: the descriptor, the model-manager registration and the one encode call; the tower itself is the core's."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_control.loaders.controlnet import file_hash, manager_key
from graft_core.loading.meta import LoadError
from graft_core.loading.state_dict import read_header
from graft_core.text import api
from graft_core.text.vision.towers import detect_image_encoder

LOADER = "graft_control.image_encoder"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

g.model_rule("clip_vision", subtype="siglip", description="SigLIP so400m-patch14-384 vision tower (729 tokens; FLUX.1 Redux)",
             tensors=[{"name": "vision_model.embeddings.position_embedding.weight", "shape": [729, 1152]},
                      {"name": "vision_model.post_layernorm.weight"}])


def image_encoder_descriptor(path: str | Path, *, sha256: str | None = None, dtype: str = "fp16", name: str | None = None) -> dict[str, Any]:
    """The descriptor of a CLIP / SigLIP / SigLIP2 vision file (header only; nothing is loaded)."""
    path = Path(path)
    if dtype not in DTYPES:
        raise g.UserError(f"dtype must be one of {list(DTYPES)}, got {dtype!r}")
    header, _ = read_header(path)
    try:
        info = detect_image_encoder(header)
    except ValueError as err:
        raise g.UserError(f"{path.name} is not a CLIP or SigLIP vision encoder in the Hugging Face layout: {err}") from err
    identity = file_hash(path, sha256)
    return {"loader": LOADER, "key": manager_key(identity, dtype, LOADER), "arch": "clip_vision", "name": name or path.stem,
            "path": str(path), "file": {"sha256": identity, "path": str(path)}, "dtype": dtype, "subtype": info.kind,
            "tokens": info.positions, "hidden": info.hidden, "patch": info.patch, "bytes": info.layers * 12 * info.hidden * info.hidden * DTYPES[dtype].itemsize}


@g.model_loader(LOADER)
def load_image_encoder(descriptor: dict[str, Any]) -> torch.nn.Module:
    """The tower of a descriptor on the CPU (the manager moves it to the card for a use)."""
    try:
        return api.load_image_encoder(descriptor["path"], device="cpu", dtype=DTYPES[descriptor["dtype"]])
    except LoadError as err:
        raise g.ModelLoadError(f"{descriptor.get('name', 'image encoder')}: {err}") from err
    except g.Unsupported as err:  # a quantised file in a format core does not read
        raise g.Unsupported(f"{descriptor.get('name', 'image encoder')}: {err}") from err


def encode(encoder: Any, pictures: list[Any]) -> dict[str, torch.Tensor]:
    """`last_hidden_state` [N, T, D] (plus `image_embeds` / `pooled` when the tower has them) of the pictures, on the CPU."""
    out = api.encode_images(encoder.module, pictures)
    return {k: v.detach().float().cpu() for k, v in out.items() if isinstance(v, torch.Tensor) and k in ("last_hidden_state", "image_embeds", "pooled")}
