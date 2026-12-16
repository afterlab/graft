"""Wan S2V from a scaled fp8 file hears the speech as from a bf16 one: every linear of the audio encoder is quantised in
the release file, and its global vector drives the AdaLayerNorm before each audio injection."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch import nn


def scaled_fp8(weights: dict, linears: set[str]) -> dict:
    """The release's layout: fp8 weights with `scale_weight` beside them and the `scaled_fp8` marker."""
    from graft_core.components.quant.formats.fp8_scaled import quantize_fp8_scaled

    out = {"scaled_fp8": torch.zeros(0, dtype=torch.float8_e4m3fn)}
    for key, value in weights.items():
        if key.removesuffix(".weight") in linears and key.endswith(".weight"):
            out[key], out[key.removesuffix("weight") + "scale_weight"] = quantize_fp8_scaled(value)
        else:
            out[key] = value.to(torch.bfloat16)
    return out


def run(family, ctx) -> list[str]:
    if family.NAME != "wan_s2v":
        return []
    from safetensors.torch import save_file

    from graft_core.families.wan.s2v import loaders
    from graft_core.families.wan.s2v.network import WanS2VModel

    weights = family.tiny_weights(5)
    plain = WanS2VModel(family.tiny_config()).eval()
    plain.load_state_dict(weights)
    linears = {name for name, module in plain.named_modules() if type(module) is nn.Linear and name.startswith(("blocks.", "audio_injector.", "casual_"))}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "tiny-s2v-fp8-scaled.safetensors")
        save_file(scaled_fp8(weights, linears), str(path))
        quantised = loaders.build(str(path))
    problems = []
    if type(quantised.casual_audio_encoder.encoder.final_linear) is nn.Linear:
        problems.append("Wan S2V: the scaled fp8 audio encoder was not loaded quantised (the check proves nothing)")
    speech = torch.randn(1, family.AUDIO_LAYERS + 1, family.AUDIO_DIM, 16, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        for what, want, got in zip(("global vector", "tokens"), plain.casual_audio_encoder(speech), quantised.casual_audio_encoder(speech)):
            off = float((want - got).norm() / want.norm())
            if not off < 0.1:
                problems.append(f"Wan S2V: the speech's {what} from a scaled fp8 file differ from the plain file's by {off:.2f} of their size")
    return problems
