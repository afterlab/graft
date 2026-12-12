"""Model loaders for the FLUX components: rebuild a module from its descriptor (python-sdk.md section 4).

The transformer is one manager entry (fp8, bf16, GGUF, optionally NF4); CLIP-L and T5-XXL are one entry
(`FluxTextEncoders`, towers `clip_l` and `t5`, so LoRA text-encoder adapters find them), always used together.
"""

from __future__ import annotations

from typing import Any

import leaxer as lx
import torch
from torch import nn

from leaxer_core.flux.descriptors import ENCODER_LOADER, TRANSFORMER_LOADER, storage_dtype
from leaxer_core.flux.nf4 import quantize_nf4
from leaxer_core.flux.t5 import load_t5
from leaxer_core.flux.text import load_clip_l
from leaxer_core.flux.transformer import load_transformer


class FluxTextEncoders(nn.Module):
    """CLIP-L (pooled output) and T5-XXL (sequence), the two text towers of FLUX.1."""

    def __init__(self, clip_l: nn.Module, t5: nn.Module):
        super().__init__()
        self.clip_l, self.t5 = clip_l, t5


@lx.model_loader(TRANSFORMER_LOADER)
def load_flux_transformer(descriptor: dict[str, Any]) -> nn.Module:
    model, _info, _report = load_transformer(descriptor["path"], device="cpu", storage=storage_dtype(descriptor.get("weight_dtype", "auto")))
    if descriptor.get("quantize") == "nf4":
        quantize_nf4(model)
    return model


@lx.model_loader(ENCODER_LOADER)
def load_flux_encoders(descriptor: dict[str, Any]) -> FluxTextEncoders:
    clip_l = load_clip_l(descriptor["clip_path"], device="cpu", dtype=torch.float16)
    t5, _info = load_t5(descriptor["path"], device="cpu", storage=storage_dtype(descriptor.get("t5_dtype", "auto")))
    return FluxTextEncoders(clip_l, t5)
