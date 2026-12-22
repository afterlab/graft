"""OmniVoice configuration, read from a model folder's config.json (the fields of OmniVoiceConfig and its Qwen3 language model)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class OmniVoiceError(ValueError):
    """A problem the user can fix (missing file, unsupported folder, bad input)."""


@dataclass(frozen=True)
class LLMConfig:
    """The Qwen3 stack under OmniVoice (read bidirectionally: every position sees every position)."""

    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    vocab: int
    rope_theta: float

    @classmethod
    def read(cls, d: dict) -> "LLMConfig":
        if d.get("model_type", "qwen3") != "qwen3":
            raise OmniVoiceError(f"the language model of this folder is {d.get('model_type')!r}, not qwen3")
        rope = d.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise OmniVoiceError(f"unsupported rope type {rope.get('rope_type')!r} (OmniVoice uses plain rotary positions)")
        heads = int(d["num_attention_heads"])
        return cls(hidden=int(d["hidden_size"]), intermediate=int(d["intermediate_size"]), layers=int(d["num_hidden_layers"]), heads=heads,
                   kv_heads=int(d["num_key_value_heads"]), head_dim=int(d.get("head_dim") or int(d["hidden_size"]) // heads),
                   eps=float(d.get("rms_norm_eps", 1e-6)), vocab=int(d["vocab_size"]),
                   rope_theta=float(rope.get("rope_theta", d.get("rope_theta", 10000.0))))


@dataclass(frozen=True)
class ModelConfig:
    llm: LLMConfig
    audio_vocab: int  # codes of one codebook, plus the mask
    mask_id: int
    codebooks: int

    @classmethod
    def read(cls, d: dict) -> "ModelConfig":
        if d.get("model_type") != "omnivoice":
            raise OmniVoiceError(f"this folder's config.json says model_type {d.get('model_type')!r}, not omnivoice")
        return cls(llm=LLMConfig.read(d["llm_config"]), audio_vocab=int(d.get("audio_vocab_size", 1025)),
                   mask_id=int(d.get("audio_mask_id", 1024)), codebooks=int(d.get("num_audio_codebook", 8)))

    @classmethod
    def load(cls, folder: Path) -> "ModelConfig":
        try:
            return cls.read(json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError) as exc:
            if isinstance(exc, OmniVoiceError):
                raise
            raise OmniVoiceError(f"cannot read config.json of this OmniVoice folder ({type(exc).__name__}: {exc})") from None


# Generation settings fixed at the authors' defaults (OmniVoiceGenerationConfig).
T_SHIFT = 0.1
LAYER_PENALTY = 5.0
POSITION_TEMPERATURE = 5.0
CHUNK_SECONDS = 15.0  # long text is spoken in pieces of about this length once the estimate passes the threshold
CHUNK_THRESHOLD_SECONDS = 30.0
PAD_SECONDS = 0.1
FADE_SECONDS = 0.1
