"""Hunyuan3D 2.1 shape networks: configs read from the tensor shapes, plus the facts the shapes cannot give.

One checkpoint holds three networks under the prefixes `model.` (the denoising DiT), `vae.` (the ShapeVAE) and
`conditioner.main_image_encoder.model.` (a DINOv2 ViT in transformers' layout). Widths, depths, heads (from the q/k
norm gains), the mixture-of-experts layers, the skip-connected layers and the Fourier frequencies all come from shapes.
What shapes cannot give is fixed here from the release's published config: 4096 latent tokens, top-2 expert routing
and the latent scale factor.

`Conventions` holds the choices the weight layout leaves open (see SOURCE.md). The defaults are the reading of the
paper and the layout; `python -m graft_3d.hunyuan3d.probe` scores the alternatives on real weights.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any

DIT_PREFIX = "model."
VAE_PREFIX = "vae."
DINO_PREFIX = "conditioner.main_image_encoder.model."
PARTS = {"dit": DIT_PREFIX, "vae": VAE_PREFIX, "dino": DINO_PREFIX}

NUM_LATENTS = 4096  # latent tokens of the release (vecset length)
MOE_TOP_K = 2
SCALE_FACTOR = 1.0039506158752403  # DiT latent = VAE latent * scale factor
BOX = 1.01  # half-size of the decoded volume


def _shape(shapes: dict[str, Any], key: str) -> tuple[int, ...] | None:
    s = shapes.get(key)
    return None if s is None else tuple(getattr(s, "shape", s))


def _indices(shapes: dict[str, Any], prefix: str, suffix: str = "") -> list[int]:
    pat = re.compile(re.escape(prefix) + r"(\d+)\." + re.escape(suffix))
    return sorted({int(m.group(1)) for k in shapes if (m := pat.match(k))})


@dataclass
class Conventions:
    """Choices the weight layout does not fix (defaults: the paper and the layout's module order)."""

    skip_first: bool = True  # skip layers take cat([skip, x]) (else cat([x, skip]))
    norm2_cross: bool = True  # norm2 feeds the cross-attention and norm3 the MLP (else swapped)
    time_scale: float = 1.0  # the DiT's time input is t * time_scale, t in [0, 1]
    sin_first: bool = True  # sinusoidal time features are [sin, cos] (else [cos, sin])
    noise_at_zero: bool = True  # flow time 0 = noise, 1 = data, velocity = data - noise (else the reverse)
    moe_renorm: bool = False  # top-k expert weights renormalised to sum 1
    dit_fused_heads: bool = True  # the DiT's to_q/to_k/to_v (cross-attention: to_k/to_v) are slices of one projection split per head
    qkv_per_head: bool = True  # VAE fused projections split per head (shap-e layout) rather than as whole blocks
    fourier_coord_major: bool = True  # Fourier features ordered coordinate-major (x f0..f7, y f0..f7, z f0..f7)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any] | None) -> "Conventions":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (raw or {}).items() if k in names})


@dataclass
class DiTConfig:
    in_channels: int
    hidden: int
    depth: int
    heads: int
    context: int
    mlp_hidden: int
    time_hidden: int
    moe_layers: list[int]
    skip_layers: list[int]
    num_experts: int
    expert_hidden: int
    top_k: int = MOE_TOP_K
    num_latents: int = NUM_LATENTS
    conv: Conventions = field(default_factory=Conventions)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["conv"] = self.conv.to_json()
        return d

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "DiTConfig":
        return cls(**{**raw, "conv": Conventions.from_json(raw.get("conv"))})


@dataclass
class VAEConfig:
    embed_dim: int
    width: int
    heads: int
    decoder_layers: int
    encoder_layers: int
    num_freqs: int
    point_feats: int
    mlp_hidden: int
    scale_factor: float = SCALE_FACTOR
    conv: Conventions = field(default_factory=Conventions)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["conv"] = self.conv.to_json()
        return d

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "VAEConfig":
        return cls(**{**raw, "conv": Conventions.from_json(raw.get("conv"))})


def dit_config(shapes: dict[str, Any], conv: Conventions | None = None) -> DiTConfig:
    """Config of a DiT state dict (keys without the `model.` prefix)."""
    hidden, cin = _shape(shapes, "x_embedder.weight")
    head_dim = _shape(shapes, "blocks.0.attn1.q_norm.weight")[0]
    moe = _indices(shapes, "blocks.", "moe.gate.weight")
    experts = _indices(shapes, f"blocks.{moe[0]}.moe.experts.") if moe else []
    mlp_blocks = _indices(shapes, "blocks.", "mlp.fc1.weight")
    return DiTConfig(
        in_channels=cin, hidden=hidden, depth=len(_indices(shapes, "blocks.")), heads=hidden // head_dim,
        context=_shape(shapes, "blocks.0.attn2.to_k.weight")[1],
        mlp_hidden=_shape(shapes, f"blocks.{mlp_blocks[0]}.mlp.fc1.weight")[0] if mlp_blocks else 4 * hidden,
        time_hidden=_shape(shapes, "t_embedder.mlp.0.weight")[0], moe_layers=moe, skip_layers=_indices(shapes, "blocks.", "skip_linear.weight"),
        num_experts=len(experts), expert_hidden=_shape(shapes, f"blocks.{moe[0]}.moe.experts.0.net.0.proj.weight")[0] if moe else 0,
        conv=conv or Conventions(),
    )


def vae_config(shapes: dict[str, Any], conv: Conventions | None = None) -> VAEConfig:
    """Config of a ShapeVAE state dict (keys without the `vae.` prefix)."""
    width, embed = _shape(shapes, "post_kl.weight")
    head_dim = _shape(shapes, "transformer.resblocks.0.attn.attention.q_norm.weight")[0]
    query_in = _shape(shapes, "geo_decoder.query_proj.weight")[1]
    point_in = _shape(shapes, "encoder.input_proj.weight")
    return VAEConfig(
        embed_dim=embed, width=width, heads=width // head_dim, decoder_layers=len(_indices(shapes, "transformer.resblocks.")),
        encoder_layers=len(_indices(shapes, "encoder.self_attn.resblocks.")), num_freqs=(query_in - 3) // 6,
        point_feats=(point_in[1] - query_in) if point_in else 0, mlp_hidden=_shape(shapes, "transformer.resblocks.0.mlp.c_fc.weight")[0],
        conv=conv or Conventions(),
    )


def dino_config(shapes: dict[str, Any]) -> dict[str, Any]:
    """transformers Dinov2Config arguments of a DINOv2 state dict (keys without the conditioner prefix)."""
    hidden, _, patch, _ = _shape(shapes, "embeddings.patch_embeddings.projection.weight")
    tokens = _shape(shapes, "embeddings.position_embeddings")[1]
    grid = round((tokens - 1) ** 0.5)
    if grid * grid + 1 != tokens:
        raise ValueError(f"DINOv2 position embeddings of {tokens} tokens are not a square grid plus the class token")
    return {"hidden_size": hidden, "num_hidden_layers": len(_indices(shapes, "encoder.layer.")), "num_attention_heads": max(1, hidden // 64),
            "intermediate_size": _shape(shapes, "encoder.layer.0.mlp.fc1.weight")[0], "patch_size": patch, "image_size": grid * patch,
            "layer_norm_eps": 1e-6, "layerscale_value": 1.0, "use_swiglu_ffn": False, "qkv_bias": "encoder.layer.0.attention.attention.query.bias" in shapes
            or "encoder.layer.0.attention.q_proj.bias" in shapes}
