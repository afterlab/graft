"""wav2vec2 speech features for the audio-driven Wan models (S2V; InfiniteTalk reuses them): the transformers
`Wav2Vec2ForCTC` classes with the sizes of the release's wav2vec2-large-xlsr-53-english (config numbers below, from its
config.json), the audio normalised as its feature extractor does (16 kHz mono, zero mean, unit variance), every hidden
state (embeddings + 24 layers = 25), resampled from the network's 50 Hz to 30 Hz and picked at the video frame times
(Wan-Video/Wan2.2 `wan/modules/s2v/audio_encoder.py`: `linear_interpolation`, `get_audio_embed_bucket_fps`, Apache-2.0).

The file is the transformers layout (`wav2vec2.feature_extractor...`, `wav2vec2.encoder.layers.N...`, `lm_head`), as the
release folder's model.safetensors and the single-file audio_encoders/wav2vec2_large_english release; the weight-norm
pair of the positional convolution is renamed to transformers' parametrization names. The base layout (chinese-wav2vec2-base
of InfiniteTalk: no convolution biases, one group norm, the post-norm encoder) is read from the header as well.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import graft as g
import numpy as np
import torch
import torch.nn.functional as F

LOADER = "graft_core.wav2vec2"
SAMPLE_RATE = 16000
FEATURE_RATE = 50  # wav2vec2 frames per second (320-sample hop at 16 kHz)
VIDEO_RATE = 30  # the reference resamples the features to 30 per second, then picks them at the video's frame times
PREFIXES = ("", "wav2vec2.", "model.", "audio_encoder.")
MARKERS = ("feature_extractor.conv_layers.0.conv.weight", "encoder.layers.0.attention.q_proj.weight", "feature_projection.projection.weight")

# wav2vec2-large-xlsr-53-english (config.json of the release folder); sizes not in the header come from here.
RELEASE = dict(conv_bias=True, conv_dim=(512,) * 7, conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2),
               do_stable_layer_norm=True, feat_extract_activation="gelu", feat_extract_norm="layer", hidden_act="gelu", hidden_size=1024,
               intermediate_size=4096, layer_norm_eps=1e-5, num_attention_heads=16, num_conv_pos_embedding_groups=16,
               num_conv_pos_embeddings=128, num_feat_extract_layers=7, num_hidden_layers=24, vocab_size=33, apply_spec_augment=False,
               layerdrop=0.0, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0)


class NotWav2Vec2(ValueError):
    pass


def find_prefix(header: dict[str, Any]) -> str:
    for p in PREFIXES:
        if all(p + m in header for m in MARKERS):
            return p
    raise NotWav2Vec2("not a wav2vec2 file (no feature_extractor / encoder.layers / feature_projection tensors)")


def config_from(header: dict[str, Any], prefix: str) -> Any:
    """A transformers Wav2Vec2Config sized from the header (layers, width, feed-forward, convolution stack, head count
    by the release's 64-wide heads)."""
    from transformers import Wav2Vec2Config

    def shape(key: str) -> tuple[int, ...]:
        v = header[prefix + key]
        return tuple(int(d) for d in getattr(v, "shape", v))

    layers = {int(k[len(prefix):].split(".")[2]) for k in header if k.startswith(prefix + "encoder.layers.")}
    convs = sorted({int(k[len(prefix):].split(".")[2]) for k in header if k.startswith(prefix + "feature_extractor.conv_layers.")})
    hidden = shape("feature_projection.projection.weight")[0]
    pos = shape("encoder.pos_conv_embed.conv.weight_v") if prefix + "encoder.pos_conv_embed.conv.weight_v" in header else \
        shape("encoder.pos_conv_embed.conv.parametrizations.weight.original1")
    kernel = tuple(shape(f"feature_extractor.conv_layers.{i}.conv.weight")[2] for i in convs)
    stride = RELEASE["conv_stride"][: len(convs)] if kernel == RELEASE["conv_kernel"][: len(convs)] else tuple(max(1, k // 2) for k in kernel)
    # wav2vec2-base layouts (chinese-wav2vec2-base of InfiniteTalk, wav2vec2-base): no convolution biases and one group norm
    # on the first convolution, which go with the post-norm encoder (do_stable_layer_norm false) in every release; the
    # large ones (this module's RELEASE) have biases, a layer norm per convolution and the pre-norm encoder.
    group = prefix + "feature_extractor.conv_layers.0.layer_norm.weight" in header and \
        prefix + "feature_extractor.conv_layers.1.layer_norm.weight" not in header
    norms = dict(feat_extract_norm="group", do_stable_layer_norm=False) if group else {}
    cfg = dict(RELEASE, **norms, conv_bias=prefix + "feature_extractor.conv_layers.0.conv.bias" in header, hidden_size=hidden, num_hidden_layers=max(layers) + 1, intermediate_size=shape("encoder.layers.0.feed_forward.intermediate_dense.weight")[0],
               num_attention_heads=max(1, hidden // 64), conv_dim=tuple(shape(f"feature_extractor.conv_layers.{i}.conv.weight")[0] for i in convs),
               conv_kernel=kernel, conv_stride=stride, num_feat_extract_layers=len(convs), num_conv_pos_embeddings=pos[2],
               num_conv_pos_embedding_groups=hidden // pos[1])
    return Wav2Vec2Config(**cfg)


def convert(state: dict[str, Any], prefix: str) -> dict[str, Any]:
    """File keys -> the `wav2vec2.` module of Wav2Vec2ForCTC (the CTC head dropped)."""
    out = {}
    for k, v in state.items():
        if not k.startswith(prefix) or k.startswith(("lm_head.", prefix + "lm_head.")):
            continue
        name = k[len(prefix):]
        name = name.replace("pos_conv_embed.conv.weight_g", "pos_conv_embed.conv.parametrizations.weight.original0")
        name = name.replace("pos_conv_embed.conv.weight_v", "pos_conv_embed.conv.parametrizations.weight.original1")
        out[name] = v
    return out


def build(path: str | Path, *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    from transformers import Wav2Vec2Model

    from graft_core.loading.meta import LoadError, assign_weights, empty_module
    from graft_core.loading.state_dict import open_state_dict, read_header

    header, _ = read_header(path)
    prefix = find_prefix(header)
    model = empty_module(lambda: Wav2Vec2Model(config_from(header, prefix)))
    state = convert(open_state_dict(path), prefix)
    expected = set(model.state_dict())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise LoadError(f"{Path(path).name}: wav2vec2 does not match ({len(missing)} missing {missing[:4]}, {len(unexpected)} unexpected "
                        f"{unexpected[:4]})")
    assign_weights(model, state, device=device, dtype=dtype)
    return model.eval().requires_grad_(False)


@g.model_loader(LOADER)
def load_wav2vec2(descriptor: dict[str, Any]) -> torch.nn.Module:
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[descriptor.get("dtype", "fp32")]
    return build(descriptor["path"], dtype=dtype)


def prepare(audio: g.AudioValue) -> torch.Tensor:
    """The first item of `audio` as 16 kHz mono `[S]` float32, normalised like the release's feature extractor
    (do_normalize: (x - mean) / sqrt(var + 1e-7))."""
    from graft_core.audio.dsp import resample

    wave = audio.waveform[0].float().mean(dim=0)
    if int(audio.sample_rate) != SAMPLE_RATE:
        wave = resample(wave, int(audio.sample_rate), SAMPLE_RATE)
    return (wave - wave.mean()) / torch.sqrt(wave.var(unbiased=False) + 1e-7)


@torch.inference_mode()
def hidden_states(model: torch.nn.Module, wave: torch.Tensor) -> torch.Tensor:
    """Every hidden state of `wave` `[S]`: `[layers + 1, T, width]` float32 at 50 per second. The last one is the encoder's
    output, after its final norm, as the models were trained with; transformers 5 lists the large (pre-norm) encoder's
    last layer before that norm, so it is taken from `last_hidden_state`."""
    p = next(model.parameters())
    out = model(wave[None].to(g.module_device(model), p.dtype), output_hidden_states=True)
    return torch.cat([h.float() for h in (*out.hidden_states[:-1], out.last_hidden_state)]).cpu()


def feature_rate(model: torch.nn.Module) -> float:
    """Hidden-state frames per second (16 kHz over the convolution strides: 50 for the release)."""
    return SAMPLE_RATE / math.prod(getattr(getattr(model, "config", None), "conv_stride", None) or RELEASE["conv_stride"])


def to_video_rate(feat: torch.Tensor, input_fps: float = FEATURE_RATE, output_fps: float = VIDEO_RATE) -> torch.Tensor:
    """`linear_interpolation` of the reference: `[L, T, C]` at input_fps -> `[L, int(T / input_fps * output_fps), C]`."""
    length = int(feat.shape[1] / float(input_fps) * output_fps)
    return F.interpolate(feat.transpose(1, 2), size=length, align_corners=True, mode="linear").transpose(1, 2)


def frame_buckets(feat: torch.Tensor, fps: float, batch_frames: int, m: int = 0) -> tuple[torch.Tensor, int]:
    """`get_audio_embed_bucket_fps` of the reference: the 30 per second features `[L, T, C]` picked at the frame times
    of a `fps` video, padded with zeros to whole clips of `batch_frames`: (`[1, L, C * (2m + 1), clips * batch_frames]`,
    clips)."""
    layers, frames, dim = feat.shape
    scale = VIDEO_RATE / fps
    clips = int(frames / (batch_frames * scale)) + 1
    count = clips * batch_frames
    pad = math.ceil(clips * batch_frames / fps * VIDEO_RATE) - frames
    duration = count / fps
    total = frames + pad
    if duration > total / VIDEO_RATE:
        raise ValueError("required_duration must be less than video length")
    times = np.linspace(0.0, duration, count, endpoint=False)
    idx = np.clip(np.round(times * VIDEO_RATE).astype(int), 0, total - 1)
    stride = int(VIDEO_RATE / fps)
    rows = []
    for bi in idx.tolist():
        if bi < frames:
            chosen = [min(max(0, c), frames - 1) for c in range(bi - m * stride, bi + (m + 1) * stride, stride)]
            rows.append(feat[:, chosen].flatten(-2, -1))
        else:
            rows.append(torch.zeros(layers, dim * (2 * m + 1)))
    out = torch.stack(rows)  # [count, L, C']
    return out.unsqueeze(0).permute(0, 2, 3, 1).contiguous(), clips


def features(model: torch.nn.Module, audio: g.AudioValue, *, fps: float, clip_frames: int) -> tuple[torch.Tensor, int]:
    """The S2V audio input of a clip sequence: `[1, 25, 1024, clips * clip_frames]` and the clip count the audio fills."""
    return frame_buckets(to_video_rate(hidden_states(model, prepare(audio)), feature_rate(model)), fps, clip_frames)
