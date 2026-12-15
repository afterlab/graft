"""Qwen3-TTS model configuration, read from a model folder's config.json and speech_tokenizer/config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LMConfig:
    """One Qwen3-style decoder stack (the talker, or the 5-layer code predictor)."""

    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    rope_theta: float
    vocab: int

    @classmethod
    def read(cls, d: dict) -> "LMConfig":
        heads = int(d["num_attention_heads"])
        return cls(hidden=int(d["hidden_size"]), intermediate=int(d["intermediate_size"]), layers=int(d["num_hidden_layers"]), heads=heads,
                   kv_heads=int(d["num_key_value_heads"]), head_dim=int(d.get("head_dim") or d["hidden_size"] // heads),
                   eps=float(d.get("rms_norm_eps", 1e-6)), rope_theta=float(d.get("rope_theta", 1e6)), vocab=int(d["vocab_size"]))


@dataclass
class SpeakerConfig:
    """The ECAPA-TDNN speaker encoder (Base models only)."""

    mel_dim: int = 128
    enc_dim: int = 1024
    channels: tuple[int, ...] = (512, 512, 512, 512, 1536)
    kernels: tuple[int, ...] = (5, 3, 3, 3, 1)
    dilations: tuple[int, ...] = (1, 2, 3, 4, 1)
    attention_channels: int = 128
    se_channels: int = 128
    res2net_scale: int = 8
    sample_rate: int = 24000


@dataclass
class ModelConfig:
    kind: str  # base | custom_voice | voice_design
    size: str
    talker: LMConfig
    predictor: LMConfig
    text_vocab: int
    text_hidden: int
    code_groups: int
    tts_bos: int
    tts_eos: int
    tts_pad: int
    codec_bos: int
    codec_eos: int
    codec_pad: int
    codec_think: int
    codec_nothink: int
    codec_think_bos: int
    codec_think_eos: int
    languages: dict[str, int]
    speakers: dict[str, int]
    dialects: dict[str, object]
    speaker_encoder: SpeakerConfig | None
    raw: dict = field(default_factory=dict, repr=False)

    @classmethod
    def read(cls, d: dict) -> "ModelConfig":
        t = d["talker_config"]
        kind = d["tts_model_type"]
        sp = None
        if kind == "base":
            se = d.get("speaker_encoder_config", {})
            sp = SpeakerConfig(enc_dim=int(se.get("enc_dim", 192)), sample_rate=int(se.get("sample_rate", 24000)))
        return cls(
            kind=kind, size=str(d.get("tts_model_size", "")), talker=LMConfig.read(t), predictor=LMConfig.read(t["code_predictor_config"]),
            text_vocab=int(t["text_vocab_size"]), text_hidden=int(t["text_hidden_size"]), code_groups=int(t["num_code_groups"]),
            tts_bos=int(d["tts_bos_token_id"]), tts_eos=int(d["tts_eos_token_id"]), tts_pad=int(d["tts_pad_token_id"]),
            codec_bos=int(t["codec_bos_id"]), codec_eos=int(t["codec_eos_token_id"]), codec_pad=int(t["codec_pad_id"]),
            codec_think=int(t["codec_think_id"]), codec_nothink=int(t["codec_nothink_id"]), codec_think_bos=int(t["codec_think_bos_id"]),
            codec_think_eos=int(t["codec_think_eos_id"]), languages={k.lower(): int(v) for k, v in t.get("codec_language_id", {}).items()},
            speakers={k.lower(): int(v) for k, v in (t.get("spk_id") or {}).items()},
            dialects={k.lower(): v for k, v in (t.get("spk_is_dialect") or {}).items()}, speaker_encoder=sp, raw=d)

    @classmethod
    def load(cls, folder: Path) -> "ModelConfig":
        return cls.read(json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")))


@dataclass
class CodecConfig:
    """The 12.5 Hz speech tokenizer (decoder side by hand, encoder side Mimi from transformers)."""

    num_quantizers: int
    codebook_size: int
    codebook_dim: int
    latent_dim: int
    decoder_dim: int
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    rope_theta: float
    sliding_window: int
    layer_scale: float
    upsample_rates: tuple[int, ...]
    upsampling_ratios: tuple[int, ...]
    semantic_quantizers: int
    sample_rate: int
    valid_quantizers: int
    encoder: dict

    @property
    def hop(self) -> int:
        n = 1
        for r in (*self.upsample_rates, *self.upsampling_ratios):
            n *= r
        return n

    @classmethod
    def read(cls, d: dict) -> "CodecConfig":
        c = d["decoder_config"]
        return cls(
            num_quantizers=int(c["num_quantizers"]), codebook_size=int(c["codebook_size"]), codebook_dim=int(c["codebook_dim"]),
            latent_dim=int(c["latent_dim"]), decoder_dim=int(c["decoder_dim"]), hidden=int(c["hidden_size"]),
            intermediate=int(c["intermediate_size"]), layers=int(c["num_hidden_layers"]), heads=int(c["num_attention_heads"]),
            kv_heads=int(c["num_key_value_heads"]), head_dim=int(c["head_dim"]), eps=float(c["rms_norm_eps"]),
            rope_theta=float(c["rope_theta"]), sliding_window=int(c["sliding_window"]), layer_scale=float(c["layer_scale_initial_scale"]),
            upsample_rates=tuple(c["upsample_rates"]), upsampling_ratios=tuple(c["upsampling_ratios"]),
            semantic_quantizers=int(c.get("num_semantic_quantizers", 1)), sample_rate=int(d["output_sample_rate"]),
            valid_quantizers=int(d["encoder_valid_num_quantizers"]), encoder=dict(d["encoder_config"]))

    @classmethod
    def load(cls, folder: Path) -> "CodecConfig":
        return cls.read(json.loads((Path(folder) / "speech_tokenizer" / "config.json").read_text(encoding="utf-8")))
