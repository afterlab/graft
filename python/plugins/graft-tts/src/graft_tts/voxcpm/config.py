"""VoxCPM2 configuration, read from a model folder's config.json (the fields OpenBMB/VoxCPM's VoxCPMConfig reads, with its defaults)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path


class VoxCPMError(ValueError):
    """A problem the user can fix (missing file, unsupported folder, bad input)."""


@dataclass(frozen=True)
class LMConfig:
    """One MiniCPM-4 stack: the text-semantic LM, the residual acoustic LM, the local encoder or the local DiT."""

    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    vocab: int
    rope_theta: float
    max_positions: int
    original_max_positions: int
    short_factor: tuple[float, ...]
    long_factor: tuple[float, ...]
    use_mup: bool
    scale_emb: float
    scale_depth: float
    no_rope: bool = False

    @property
    def residual_scale(self) -> float:
        """muP: each block's output is scaled by scale_depth / sqrt(layers) before it is added (1 without muP)."""
        return self.scale_depth / math.sqrt(self.layers) if self.use_mup else 1.0

    @property
    def embed_scale(self) -> float:
        """muP: token embeddings are multiplied by scale_emb (1 without muP)."""
        return self.scale_emb if self.use_mup else 1.0

    @classmethod
    def read(cls, d: dict) -> "LMConfig":
        rope = d.get("rope_scaling") or {}
        if rope and rope.get("type", "longrope") != "longrope":
            raise VoxCPMError(f"unsupported rope_scaling type {rope.get('type')!r} (VoxCPM2 uses longrope)")
        heads = int(d["num_attention_heads"])
        head_dim = int(d.get("kv_channels") or int(d["hidden_size"]) // heads)
        half = head_dim // 2
        short = tuple(float(x) for x in rope.get("short_factor", [1.0] * half))
        long = tuple(float(x) for x in rope.get("long_factor", short))
        if len(short) != half or len(long) != half:
            raise VoxCPMError(f"rope_scaling factors have {len(short)} entries; the heads need {half}")
        return cls(hidden=int(d["hidden_size"]), intermediate=int(d["intermediate_size"]), layers=int(d["num_hidden_layers"]), heads=heads,
                   kv_heads=int(d["num_key_value_heads"]), head_dim=head_dim, eps=float(d.get("rms_norm_eps", 1e-6)),
                   vocab=int(d["vocab_size"]), rope_theta=float(d.get("rope_theta", 10000.0)),
                   max_positions=int(d.get("max_position_embeddings", 32768)),
                   original_max_positions=int(rope.get("original_max_position_embeddings", d.get("max_position_embeddings", 32768))),
                   short_factor=short, long_factor=long, use_mup=bool(d.get("use_mup", True)), scale_emb=float(d["scale_emb"]),
                   scale_depth=float(d["scale_depth"]))

    def part(self, *, hidden: int | None = None, intermediate: int | None = None, heads: int | None = None, layers: int | None = None,
             head_dim: int | None = None, vocab: int = 0, no_rope: bool = False) -> "LMConfig":
        """A copy for one of the smaller stacks (upstream copies lm_config and overrides these fields)."""
        return replace(self, hidden=hidden or self.hidden, intermediate=intermediate or self.intermediate, heads=heads or self.heads,
                       layers=layers or self.layers, head_dim=head_dim or ((hidden or self.hidden) // (heads or self.heads)), vocab=vocab,
                       no_rope=no_rope)


@dataclass(frozen=True)
class VAEConfig:
    encoder_dim: int = 128
    encoder_rates: tuple[int, ...] = (2, 5, 8, 8)
    latent_dim: int = 64
    decoder_dim: int = 2048
    decoder_rates: tuple[int, ...] = (8, 6, 5, 2, 2, 2)
    depthwise: bool = True
    sample_rate: int = 16000
    out_sample_rate: int = 48000
    sr_bin_boundaries: tuple[int, ...] | None = (20000, 30000, 40000)

    @property
    def chunk(self) -> int:
        """Input samples per latent frame."""
        return math.prod(self.encoder_rates)

    @property
    def decode_chunk(self) -> int:
        """Output samples per latent frame."""
        return math.prod(self.decoder_rates)

    @classmethod
    def read(cls, d: dict | None) -> "VAEConfig":
        d = dict(d or {})
        if d.get("use_noise_block"):
            raise VoxCPMError("AudioVAE configs with a noise block are not supported (VoxCPM2 has none)")
        if d.get("cond_type", "scale_bias") != "scale_bias" or d.get("cond_out_layer"):
            raise VoxCPMError("only the scale_bias sample-rate conditioning of AudioVAE V2 is supported")
        base = cls()
        bounds = d.get("sr_bin_boundaries", base.sr_bin_boundaries)
        return cls(encoder_dim=int(d.get("encoder_dim", base.encoder_dim)), encoder_rates=tuple(d.get("encoder_rates", base.encoder_rates)),
                   latent_dim=int(d.get("latent_dim", base.latent_dim)), decoder_dim=int(d.get("decoder_dim", base.decoder_dim)),
                   decoder_rates=tuple(d.get("decoder_rates", base.decoder_rates)), depthwise=bool(d.get("depthwise", True)),
                   sample_rate=int(d.get("sample_rate", base.sample_rate)), out_sample_rate=int(d.get("out_sample_rate", base.out_sample_rate)),
                   sr_bin_boundaries=None if bounds is None else tuple(int(x) for x in bounds))


@dataclass(frozen=True)
class ModelConfig:
    lm: LMConfig
    residual: LMConfig
    encoder: LMConfig
    dit: LMConfig
    patch_size: int
    feat_dim: int
    fsq_latent: int
    fsq_scale: int
    cfg_rate: float
    mean_mode: bool
    vae: VAEConfig
    max_length: int
    dtype: str
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def read(cls, d: dict) -> "ModelConfig":
        if str(d.get("architecture", "")).lower() != "voxcpm2":
            raise VoxCPMError(f"this config.json is for {d.get('architecture') or 'another model'!r}, not voxcpm2")
        lm = LMConfig.read(d["lm_config"])
        enc, dit = d["encoder_config"], d["dit_config"]

        def part(c: dict) -> LMConfig:
            return lm.part(hidden=int(c["hidden_dim"]), intermediate=int(c["ffn_dim"]), heads=int(c["num_heads"]), layers=int(c["num_layers"]),
                           head_dim=c.get("kv_channels"))

        cfm = dit.get("cfm_config", {})
        if cfm.get("solver", "euler") != "euler":
            raise VoxCPMError(f"unsupported CFM solver {cfm.get('solver')!r}")
        return cls(lm=lm, residual=lm.part(layers=int(d.get("residual_lm_num_layers", 8)), head_dim=lm.head_dim,
                                           no_rope=bool(d.get("residual_lm_no_rope", False))),
                   encoder=part(enc), dit=part(dit), patch_size=int(d.get("patch_size", 4)), feat_dim=int(d.get("feat_dim", 64)),
                   fsq_latent=int(d.get("scalar_quantization_latent_dim", 512)), fsq_scale=int(d.get("scalar_quantization_scale", 9)),
                   cfg_rate=float(cfm.get("inference_cfg_rate", 1.0)), mean_mode=bool(dit.get("mean_mode", dit.get("dit_mean_mode", False))),
                   vae=VAEConfig.read(d.get("audio_vae_config")), max_length=int(d.get("max_length", 8192)), dtype=str(d.get("dtype", "bfloat16")),
                   raw=d)

    @classmethod
    def load(cls, folder: Path) -> "ModelConfig":
        return cls.read(json.loads((Path(folder) / "config.json").read_text(encoding="utf-8")))
