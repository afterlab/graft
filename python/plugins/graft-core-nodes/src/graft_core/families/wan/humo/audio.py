"""HuMo's audio features (Phantom-video/HuMo `humo/utils/audio_processor_whisper.py` and `humo/generate.py`, Apache-2.0):
the Whisper-large-v3 encoder over 30 s log-mel windows (transformers' WhisperFeatureExtractor, 128 mel bins), every
hidden state kept (embeddings + 32 layers, 50 per second), averaged in five groups (states 0-7, 8-15, 16-23, 24-31 and the
last one), resampled linearly to 25 per second, then cut into one window of 8 feature frames per latent frame: frame 0
gets 3 zero frames and frames -2..2, latent frame i > 0 the frames 4 (i - 1) + 1 - 2 .. 4 i + 1 + 2 (zeros outside the
audio). Latent frames of the reference pictures get zero windows.

The encoder is transformers' WhisperEncoder built from the file's sizes; only the `encoder.` tensors are read (ComfyUI's
`whisper_large_v3_fp16` and the Hugging Face `model.safetensors` both carry them under `model.encoder.`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
import torch
import torch.nn.functional as F

from graft_core.audio import ops
from graft_core.families.wan.humo import config as HC

LOADER = "graft_core.wan_humo_whisper"
PREFIXES = ("model.encoder.", "encoder.")
_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}

g.arch_spec("whisper", "Whisper")
# HuMo reads the large encoder's features (1280 wide); the smaller Whisper sizes have the same layout.
RULES = [g.model_rule("audio_encoder", arch="whisper", subtype=subtype, prefixes=["", "model."], description=what,
                      tensors=[{"name": "encoder.conv1.weight", "shape": [None, None, 3]},
                               {"name": "encoder.conv2.weight", "shape": [None, None, 3]},
                               {"name": "encoder.embed_positions.weight", "shape": [None, width]},
                               {"name": "encoder.layer_norm.weight", "shape": [None]}])
         for subtype, width, what in (("whisper_large", 1280, "Whisper large encoder (HuMo audio)"), (None, None, "Whisper encoder"))]


def encoder_prefix(names) -> str:
    for p in PREFIXES:
        if p + "conv1.weight" in names:
            return p
    raise ValueError("not a Whisper file (no encoder.conv1.weight)")


def whisper_config(header: dict[str, Any]):
    """transformers' WhisperConfig for the encoder in `header` (sizes from the shapes; heads are width / 64)."""
    from transformers import WhisperConfig

    p = encoder_prefix(header)

    def shape(k: str) -> tuple[int, ...]:
        return tuple(int(d) for d in getattr(header[p + k], "shape", header[p + k]))

    width, mels = shape("conv1.weight")[:2]
    layers = 1 + max(int(k[len(p):].split(".")[1]) for k in header if k.startswith(p + "layers."))
    return WhisperConfig(d_model=width, num_mel_bins=mels, encoder_layers=layers, encoder_attention_heads=max(1, width // 64),
                         encoder_ffn_dim=shape("layers.0.fc1.weight")[0], max_source_positions=shape("embed_positions.weight")[0],
                         decoder_layers=1, decoder_attention_heads=max(1, width // 64), decoder_ffn_dim=8, vocab_size=8)


@g.model_loader(LOADER)
def load_whisper(descriptor: dict[str, Any]) -> Any:
    from safetensors import safe_open
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    from graft_core.loading.meta import assign_weights, empty_module
    from graft_core.loading.state_dict import read_header

    path = descriptor["path"]
    header, _ = read_header(path)
    cfg = whisper_config(header)
    p = encoder_prefix(header)
    model = empty_module(lambda: WhisperEncoder(cfg))
    with safe_open(str(path), framework="pt") as f:
        state = {k[len(p):]: f.get_tensor(k) for k in f.keys() if k.startswith(p)}
    assign_weights(model, state, device="cpu", dtype=_DTYPES.get(str(descriptor.get("dtype", "fp32")), torch.float32))
    return model.eval().requires_grad_(False)


def groups(layers: int) -> tuple[tuple[int, int], ...]:
    """The release's five groups of hidden states for a `layers`-layer encoder (32: 0-8, 8-16, 16-24, 24-32, 32)."""
    q = layers // 4
    return ((0, q), (q, 2 * q), (2 * q, 3 * q), (3 * q, 4 * q), (layers, layers + 1))


def to_25fps(x: torch.Tensor) -> torch.Tensor:
    """`[T, C]` at 50 per second -> 25 per second (the release's linear_interpolation_fps, align_corners=True)."""
    n = int(x.shape[0] / float(HC.FEATURE_RATE) * HC.FPS)
    return F.interpolate(x.t()[None], size=max(1, n), mode="linear", align_corners=True)[0].t()


def features(encoder: torch.nn.Module, audio: g.AudioValue, check=None) -> torch.Tensor:
    """Whisper features of `audio` at 25 per second: `[T, 5, width]` float32 on the CPU."""
    from transformers import WhisperFeatureExtractor

    wave = audio.waveform[0] if audio.waveform.ndim == 3 else audio.waveform
    mono = ops.resample(ops.to_mono(wave.float().cpu()), int(audio.sample_rate), HC.SAMPLE_RATE)[0].numpy()
    cfg = encoder.config
    fe = WhisperFeatureExtractor(feature_size=cfg.num_mel_bins, sampling_rate=HC.SAMPLE_RATE)
    mels = torch.cat([fe(mono[i:i + HC.WHISPER_CHUNK], sampling_rate=HC.SAMPLE_RATE, return_tensors="pt").input_features
                      for i in range(0, max(1, len(mono)), HC.WHISPER_CHUNK)], dim=-1)
    device, p = g.module_device(encoder), next(encoder.parameters())
    window = 2 * cfg.max_source_positions  # mel frames per encoder call (3000)
    states = []
    with torch.inference_mode():
        for i in range(0, mels.shape[-1], window):
            if check is not None:
                check()
            hs = encoder(mels[:, :, i:i + window].to(device, p.dtype), output_hidden_states=True).hidden_states
            states.append(torch.stack([h.float().cpu() for h in hs], dim=2))  # [1, 1500, layers + 1, width]
    emb = torch.cat(states, dim=1)[:, : (len(mono) // 640) * 2]  # 50 per second, cut to the audio (640 samples = 1/25 s)
    parts = [emb[0, :, a:b].mean(dim=1) for a, b in groups(cfg.encoder_layers)]
    return torch.stack([to_25fps(x) for x in parts], dim=1)


def windows(emb: torch.Tensor, frames: int, extra: int = 0) -> torch.Tensor:
    """Per latent frame of a `frames`-frame clip (4n+1) the window `[8, 5, width]`, plus `extra` zero windows (the
    reference pictures' frames): `[1, latents + extra, 8, 5, width]` (the release's get_audio_emb_window, frame0 = 0)."""
    n, rows, width = emb.shape
    zero = emb.new_zeros(rows, width)

    def take(lo: int, hi: int) -> torch.Tensor:
        return torch.stack([emb[i] if 0 <= i < n else zero for i in range(lo, hi)])

    s = HC.SHIFT_FRAMES
    out = [torch.cat([emb.new_zeros(3, rows, width), take(-2, 3)])]
    for i in range(1, 1 + (frames - 1) // 4):
        out.append(take(1 + 4 * (i - 1) - s, 1 + 4 * i + s))
    out += [emb.new_zeros(HC.WINDOW, rows, width)] * extra
    return torch.stack(out)[None]


def whisper_descriptor(ctx: g.Context, ref: g.ModelFileRef, device: torch.device) -> dict:
    from graft_core.family.descriptor import component, file_identity
    from graft_core.loading.state_dict import read_header

    path = ctx.resolve_model(ref)
    header, _ = read_header(path)
    try:
        cfg = whisper_config(header)
    except (ValueError, KeyError) as err:
        raise g.UserError(f"{ref.name or Path(path).name}: {err}; HuMo takes Whisper-large-v3 (whisper_large_v3)") from err
    dtype = "fp16" if device.type == "cuda" else "fp32"
    p = encoder_prefix(header)
    params = sum(int(torch.Size(getattr(t, "shape", ())).numel()) for k, t in header.items() if k.startswith(p))
    ctx.log.info("audio encoder %s: Whisper, %d layers, width %d, %d mel bins", ref.name or Path(path).name, cfg.encoder_layers,
                 cfg.d_model, cfg.num_mel_bins)
    return component(LOADER, "audio encoder", ref=ref, path=path, identity=file_identity(ref, path), dtype=dtype, arch="whisper",
                     nbytes=params * (2 if dtype == "fp16" else 4))
