"""Wan S2V hears the speech: from a scaled fp8 file as from a bf16 one (every linear of the audio encoder is quantised in the
release file, and its global vector drives the AdaLayerNorm before each audio injection), and with the last speech
feature, the one it weighs most, after the speech encoder's final norm."""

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
    return problems + speech_features()


def speech_features() -> list[str]:
    import graft as g
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    from graft_core.families.wan.s2v import audio, nodes

    speech = nodes.delayed(g.AudioValue(waveform=torch.ones(1, 1, 2400), sample_rate=24000), nodes.FIRST_DROP / 16)
    if int((speech.waveform == 0).sum()) != 24000 * nodes.FIRST_DROP // 16 or speech.waveform.shape[-1] != 2400 + 4500:
        return ["Wan S2V: the speech is not delayed by the frames the first clip drops, so the lips are early"]

    cfg = {**audio.RELEASE, "conv_dim": (16,) * 7, "hidden_size": 64, "intermediate_size": 64, "num_attention_heads": 1, "num_hidden_layers": 3}
    model = Wav2Vec2Model(Wav2Vec2Config(**cfg)).eval()
    with torch.no_grad():
        model.encoder.layer_norm.weight.fill_(3.0)
    wave = torch.randn(8000, generator=torch.Generator().manual_seed(2))
    states = audio.hidden_states(model, wave)
    with torch.inference_mode():
        last = model(wave[None]).last_hidden_state[0]
    if states.shape[0] != 4 or not torch.allclose(states[-1], last):
        return ["Wan S2V: the last speech feature is not the speech encoder's output (its final norm is missing)"]
    return []
