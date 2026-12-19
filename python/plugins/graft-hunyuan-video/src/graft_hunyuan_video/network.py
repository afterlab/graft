"""The HunyuanVideo 1.5 diffusion transformer: 8.3B, 54 dual-stream blocks of 16 x 128 heads, a 2-block token refiner for
the Qwen2.5-VL text, a byT5 glyph projection and a SigLIP image projection, joint attention with 3-axis RoPE on the
video tokens only.

The forward is diffusers' `HunyuanVideo15Transformer3DModel` (`transformer_hunyuan_video15.py`, Apache-2.0) rewritten
for Graft's call sites (seam SM17: every attention goes through `graft_core.components.attention`, the block loop
through `graft_core.patches.run_blocks`). The modules keep the checkpoint's own names (the Comfy-Org split files and
the release: `double_blocks.N.img_attn_qkv`, `txt_in.individual_token_refiner`, `byt5_in`, `vision_in.proj`,
`final_layer`), so files load without renaming; the original release's split `img_attn_q/k/v` weights are fused on
load (plain float weights only). Name map and the scale / shift order of `final_layer.adaLN_modulation` (shift
first) follow diffusers' `scripts/convert_hunyuan_video1_5_to_diffusers.py` (Apache-2.0).

Differences from diffusers that do not change any valid token's output: the text, glyph and image tokens of a row are
packed valid-first without the padding (diffusers keeps the pads and masks them), so a fully padded sequence never
reaches attention; masks are key masks (a pad query row is never read). The model time is the flow sigma in [0, 1]
(x 1000 inside, as the release's scheduler gives the network).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.patches import PatchContext, point, run_blocks

from graft_hunyuan_video.config import PREFIXES

POINTS = ("hunyuan_video15.pre_blocks", "hunyuan_video15.double.block.<i>.post")
PROBE = "cond_type_embedding.weight"
_SPLIT_QKV = ("img_attn_q", "img_attn_k", "img_attn_v", "txt_attn_q", "txt_attn_k", "txt_attn_v")


class NotHunyuanVideo15(ValueError):
    """The file is not a HunyuanVideo 1.5 diffusion model."""


@dataclass(frozen=True)
class HV15Config:
    hidden: int = 2048
    heads: int = 16
    layers: int = 54
    refiner_layers: int = 2
    mlp_hidden: int = 8192
    refiner_mlp_hidden: int = 8192
    in_channels: int = 65
    out_channels: int = 32
    patch: tuple[int, int, int] = (1, 1, 1)
    text_dim: int = 3584
    byt5_dim: int = 1472
    byt5_hidden: int = 2048
    vision_dim: int = 1152
    meanflow: bool = False
    rope_theta: float = 256.0

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def super_resolution(self) -> bool:
        """The super-resolution layout: noisy latent, condition latent + mask, low-resolution latent + mask (98 channels)."""
        return self.in_channels == 3 * self.out_channels + 2

    @property
    def rope_axes(self) -> tuple[int, int, int]:
        """(16, 56, 56) for 128-wide heads; other widths keep the same split (an eighth on time, the rest halved)."""
        t = self.head_dim // 8
        rest = (self.head_dim - t) // 2
        return (t, rest, self.head_dim - t - rest)


def strip(table: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
    for prefix in PREFIXES:
        if prefix + PROBE in table:
            return ({k[len(prefix):]: v for k, v in table.items() if k.startswith(prefix)} if prefix else dict(table)), prefix
    return dict(table), ""


def _count(shapes: Mapping[str, Any], pattern: str) -> int:
    import re

    rx = re.compile(pattern)
    ids = {int(m.group(1)) for k in shapes for m in [rx.match(k)] if m}
    return max(ids) + 1 if ids else 0


def fused_shapes(shapes: Mapping[str, tuple[int, ...]]) -> dict[str, tuple[int, ...]]:
    """Shapes with the release's split q / k / v counted as one fused `*_attn_qkv` weight."""
    out: dict[str, tuple[int, ...]] = {}
    for key, shape in shapes.items():
        parts = key.rsplit(".", 1)
        head = parts[0].rsplit(".", 1)
        if len(head) == 2 and head[1] in _SPLIT_QKV:
            fused = f"{head[0]}.{head[1][:-2]}_qkv.{parts[1]}"
            prev = out.get(fused)
            out[fused] = (shape[0] + (prev[0] if prev else 0), *shape[1:])
            continue
        out[key] = tuple(shape)
    return out


def config_from_shapes(shapes: Mapping[str, tuple[int, ...]]) -> HV15Config:
    s = fused_shapes(shapes)
    try:
        hidden, cin, pt, ph, pw = s["img_in.proj.weight"]
        head_dim = s["double_blocks.0.img_attn_q_norm.weight"][0]
        cfg = HV15Config(
            hidden=hidden, heads=hidden // head_dim, layers=_count(s, r"double_blocks\.(\d+)\."),
            refiner_layers=_count(s, r"txt_in\.individual_token_refiner\.blocks\.(\d+)\."),
            mlp_hidden=s["double_blocks.0.img_mlp.fc1.weight"][0],
            refiner_mlp_hidden=s["txt_in.individual_token_refiner.blocks.0.mlp.fc1.weight"][0],
            in_channels=cin, out_channels=s["final_layer.linear.weight"][0] // (pt * ph * pw), patch=(pt, ph, pw),
            text_dim=s["txt_in.input_embedder.weight"][1], byt5_dim=s["byt5_in.fc1.weight"][1], byt5_hidden=s["byt5_in.fc1.weight"][0],
            vision_dim=s["vision_in.proj.1.weight"][1], meanflow="time_r_in.mlp.0.weight" in s)
    except KeyError as err:
        raise NotHunyuanVideo15(f"missing {err}: not a HunyuanVideo 1.5 layout this loader reads") from err
    if cfg.hidden % head_dim or cfg.layers == 0:
        raise NotHunyuanVideo15(f"{cfg.hidden}-wide model with {head_dim}-wide heads and {cfg.layers} blocks is not a HunyuanVideo 1.5 shape")
    return cfg


# --- modules ---------------------------------------------------------------------------------------------------------


def timestep_embedding(t: torch.Tensor, dim: int = 256, max_period: float = 10000.0) -> torch.Tensor:
    """diffusers `Timesteps(dim, flip_sin_to_cos=True, downscale_freq_shift=0)`: [cos, sin], float32."""
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
    emb = t.float()[:, None] * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class MLPEmbedder(nn.Module):
    """`mlp.0` Linear, SiLU, `mlp.2` Linear (diffusers TimestepEmbedding)."""

    def __init__(self, cin: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cin, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class TextProjection(nn.Module):
    """`linear_1`, SiLU, `linear_2` (diffusers PixArtAlphaTextProjection with act silu)."""

    def __init__(self, cin: int, hidden: int):
        super().__init__()
        self.linear_1 = nn.Linear(cin, hidden)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(x)))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return h.to(x.dtype) * self.weight.to(x.dtype)


class FC(nn.Module):
    """`fc1`, activation, `fc2`."""

    def __init__(self, dim: int, hidden: int, act: str):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        h = F.silu(h) if self.act == "silu" else F.gelu(h, approximate="tanh")
        return self.fc2(h)


class ModLinear(nn.Module):
    """`linear` applied to silu(temb) (the AdaLayerNormZero projection of a dual block)."""

    def __init__(self, dim: int, n: int):
        super().__init__()
        self.linear = nn.Linear(dim, n * dim)

    def forward(self, temb: torch.Tensor) -> torch.Tensor:
        return self.linear(F.silu(temb))


def _key_mask(mask: torch.Tensor | None) -> torch.Tensor | None:
    """[B, S] bool (True = token) -> a key mask [B, 1, 1, S], or None when nothing is masked."""
    if mask is None or bool(mask.all()):
        return None
    return mask[:, None, None, :]


class RefinerBlock(nn.Module):
    def __init__(self, cfg: HV15Config):
        super().__init__()
        h = cfg.hidden
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(h, eps=1e-6)
        self.self_attn_qkv = nn.Linear(h, 3 * h)
        self.self_attn_proj = nn.Linear(h, h)
        self.norm2 = nn.LayerNorm(h, eps=1e-6)
        self.mlp = FC(h, cfg.refiner_mlp_hidden, "silu")
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(h, 2 * h))

    def forward(self, x: torch.Tensor, temb: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = self.self_attn_qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).unbind(2)
        a = attention(q, k, v, mask=mask, layout="bshd").reshape(b, n, -1)
        gate_msa, gate_mlp = self.adaLN_modulation(temb).unsqueeze(1).chunk(2, dim=-1)
        x = x + self.self_attn_proj(a) * gate_msa
        return x + self.mlp(self.norm2(x)) * gate_mlp


class TokenRefiner(nn.Module):
    """`txt_in`: the Qwen2.5-VL states through `input_embedder` and two self-attention blocks modulated by the model
    time plus the masked mean of the input states (diffusers HunyuanVideo15TokenRefiner)."""

    def __init__(self, cfg: HV15Config):
        super().__init__()
        self.input_embedder = nn.Linear(cfg.text_dim, cfg.hidden)
        self.t_embedder = MLPEmbedder(256, cfg.hidden)
        self.c_embedder = TextProjection(cfg.text_dim, cfg.hidden)
        self.individual_token_refiner = nn.Module()
        self.individual_token_refiner.blocks = nn.ModuleList([RefinerBlock(cfg) for _ in range(cfg.refiner_layers)])

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(x.dtype).unsqueeze(-1)
        pooled = ((x.float() * m.float()).sum(1) / m.float().sum(1).clamp_min(1.0)).to(x.dtype)
        temb = self.t_embedder(timestep_embedding(timestep).to(x.dtype)) + self.c_embedder(pooled)
        h = self.input_embedder(x)
        km = _key_mask(mask)
        for block in self.individual_token_refiner.blocks:
            h = block(h, temb, km)
        return h


class ByT5Projection(nn.Module):
    def __init__(self, cfg: HV15Config):
        super().__init__()
        self.layernorm = nn.LayerNorm(cfg.byt5_dim)
        self.fc1 = nn.Linear(cfg.byt5_dim, cfg.byt5_hidden)
        self.fc2 = nn.Linear(cfg.byt5_hidden, cfg.byt5_hidden)
        self.fc3 = nn.Linear(cfg.byt5_hidden, cfg.hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc3(F.gelu(self.fc2(F.gelu(self.fc1(self.layernorm(x))))))


class VisionProjection(nn.Module):
    """`vision_in.proj`: LayerNorm, Linear, GELU, Linear, LayerNorm (indexes 0, 1, 3, 4)."""

    def __init__(self, cfg: HV15Config):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(cfg.vision_dim), nn.Linear(cfg.vision_dim, cfg.vision_dim), nn.GELU(),
                                  nn.Linear(cfg.vision_dim, cfg.hidden), nn.LayerNorm(cfg.hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def rope(t: int, h: int, w: int, axes: tuple[int, int, int], theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos, sin [t * h * w, head_dim]: per axis `get_1d_rotary_pos_embed(use_real=True)` (each frequency repeated for its
    pair), the grid in (t, h, w) order."""
    grids = torch.meshgrid(*(torch.arange(n, device=device, dtype=torch.float32) for n in (t, h, w)), indexing="ij")
    cos, sin = [], []
    for dim, grid in zip(axes, grids, strict=True):
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        f = torch.outer(grid.reshape(-1), freqs)
        cos.append(f.cos().repeat_interleave(2, dim=1))
        sin.append(f.sin().repeat_interleave(2, dim=1))
    return torch.cat(cos, dim=1), torch.cat(sin, dim=1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [B, S, H, D]; interleaved pairs (diffusers `apply_rotary_emb`, unbind -1)."""
    xr, xi = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    rotated = torch.stack([-xi, xr], dim=-1).flatten(3)
    c, s = cos[None, :, None, :], sin[None, :, None, :]
    return (x.float() * c + rotated.float() * s).to(x.dtype)


class DoubleBlock(nn.Module):
    def __init__(self, cfg: HV15Config):
        super().__init__()
        h = cfg.hidden
        self.heads = cfg.heads
        for side in ("img", "txt"):
            setattr(self, f"{side}_mod", ModLinear(h, 6))
            setattr(self, f"{side}_attn_qkv", nn.Linear(h, 3 * h))
            setattr(self, f"{side}_attn_q_norm", RMSNorm(cfg.head_dim))
            setattr(self, f"{side}_attn_k_norm", RMSNorm(cfg.head_dim))
            setattr(self, f"{side}_attn_proj", nn.Linear(h, h))
            setattr(self, f"{side}_mlp", FC(h, cfg.mlp_hidden, "gelu_tanh"))

    def _qkv(self, side: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = x.shape
        q, k, v = getattr(self, f"{side}_attn_qkv")(x).view(b, n, 3, self.heads, -1).unbind(2)
        return getattr(self, f"{side}_attn_q_norm")(q), getattr(self, f"{side}_attn_k_norm")(k), v

    def forward(self, img: torch.Tensor, txt: torch.Tensor, temb: torch.Tensor, mask: torch.Tensor | None,
                freqs: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        i_shift, i_scale, i_gate, i_shift2, i_scale2, i_gate2 = self.img_mod(temb).unsqueeze(1).chunk(6, dim=-1)
        t_shift, t_scale, t_gate, t_shift2, t_scale2, t_gate2 = self.txt_mod(temb).unsqueeze(1).chunk(6, dim=-1)
        n_img = img.shape[1]
        xi = F.layer_norm(img, (img.shape[-1],), eps=1e-6) * (1 + i_scale) + i_shift
        xt = F.layer_norm(txt, (txt.shape[-1],), eps=1e-6) * (1 + t_scale) + t_shift
        qi, ki, vi = self._qkv("img", xi)
        qi, ki = apply_rope(qi, *freqs), apply_rope(ki, *freqs)
        qt, kt, vt = self._qkv("txt", xt)
        out = attention(torch.cat([qi, qt], 1), torch.cat([ki, kt], 1), torch.cat([vi, vt], 1), mask=mask, layout="bshd")
        out = out.flatten(2)
        img = img + self.img_attn_proj(out[:, :n_img]) * i_gate
        txt = txt + self.txt_attn_proj(out[:, n_img:]) * t_gate
        img = img + self.img_mlp(F.layer_norm(img, (img.shape[-1],), eps=1e-6) * (1 + i_scale2) + i_shift2) * i_gate2
        txt = txt + self.txt_mlp(F.layer_norm(txt, (txt.shape[-1],), eps=1e-6) * (1 + t_scale2) + t_shift2) * t_gate2
        return img, txt


class FinalLayer(nn.Module):
    def __init__(self, cfg: HV15Config):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.hidden, 2 * cfg.hidden))
        self.linear = nn.Linear(cfg.hidden, cfg.out_channels * math.prod(cfg.patch))

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(temb).unsqueeze(1).chunk(2, dim=-1)
        return self.linear(F.layer_norm(x, (x.shape[-1],), eps=1e-6) * (1 + scale) + shift)


class HunyuanVideo15DiT(nn.Module):
    def __init__(self, cfg: HV15Config):
        super().__init__()
        self.config = cfg
        self.img_in = nn.Module()
        self.img_in.proj = nn.Conv3d(cfg.in_channels, cfg.hidden, kernel_size=cfg.patch, stride=cfg.patch)
        self.time_in = MLPEmbedder(256, cfg.hidden)
        if cfg.meanflow:
            self.time_r_in = MLPEmbedder(256, cfg.hidden)
        self.txt_in = TokenRefiner(cfg)
        self.byt5_in = ByT5Projection(cfg)
        self.vision_in = VisionProjection(cfg)
        self.cond_type_embedding = nn.Embedding(3, cfg.hidden)
        self.double_blocks = nn.ModuleList([DoubleBlock(cfg) for _ in range(cfg.layers)])
        self.final_layer = FinalLayer(cfg)

    def _context(self, txt: torch.Tensor, txt_mask: torch.Tensor, byt5: torch.Tensor | None, byt5_mask: torch.Tensor | None,
                 vision: torch.Tensor | None, vision_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Per row: [image tokens, valid glyph tokens, valid text tokens], zero padded to the longest row, and its mask."""
        rows = []
        for i in range(txt.shape[0]):
            parts = []
            if vision is not None:
                parts.append(vision[i] if vision_mask is None else vision[i][vision_mask[i]])
            if byt5 is not None:
                parts.append(byt5[i][byt5_mask[i]])
            parts.append(txt[i][txt_mask[i]])
            rows.append(torch.cat(parts, dim=0))
        top = max(r.shape[0] for r in rows)
        out = txt.new_zeros(len(rows), top, txt.shape[-1])
        mask = torch.zeros(len(rows), top, dtype=torch.bool, device=txt.device)
        for i, r in enumerate(rows):
            out[i, : r.shape[0]] = r
            mask[i, : r.shape[0]] = True
        return out, mask

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, txt: torch.Tensor, txt_mask: torch.Tensor,
                byt5: torch.Tensor | None = None, byt5_mask: torch.Tensor | None = None, vision: torch.Tensor | None = None,
                vision_mask: torch.Tensor | None = None, timestep_r: torch.Tensor | None = None,
                patch_ctx: PatchContext | None = None) -> torch.Tensor:
        """`x` [B, C_in, T, H, W] (noisy latent, condition latent, mask), `timestep` [B] sigma in [0, 1], `txt` [B, L, 3584]
        with `txt_mask` [B, L] bool, `byt5` [B, Lg, 1472] with its mask (None: no glyph tokens), `vision` [B, 729, 1152]
        (None: text to video) with `vision_mask` [B] bool (None: every row has the image), `timestep_r` [B] the next
        sigma (MeanFlow files). Returns [B, C_out, T, H, W]."""
        cfg = self.config
        b, _, t, h, w = x.shape
        pt, ph, pw = cfg.patch
        gt, gh, gw = t // pt, h // ph, w // pw
        dtype = x.dtype
        ts = timestep.float() * 1000.0
        temb = self.time_in(timestep_embedding(ts).to(dtype))
        if cfg.meanflow and timestep_r is not None:
            temb = temb + self.time_r_in(timestep_embedding(timestep_r.float() * 1000.0).to(dtype))
        img = self.img_in.proj(x).flatten(2).transpose(1, 2)
        types = self.cond_type_embedding.weight.to(dtype)
        ctx_txt = self.txt_in(txt, ts, txt_mask) + types[0]
        ctx_byt5 = None if byt5 is None else self.byt5_in(byt5) + types[1]
        ctx_vision = None if vision is None else self.vision_in(vision) + types[2]
        vmask = None if vision_mask is None or ctx_vision is None else vision_mask[:, None].expand(-1, ctx_vision.shape[1])
        context, cmask = self._context(ctx_txt, txt_mask, ctx_byt5, byt5_mask, ctx_vision, vmask)
        mask = None if bool(cmask.all()) else torch.cat([torch.ones(b, img.shape[1], dtype=torch.bool, device=x.device), cmask], 1)[:, None, None, :]
        freqs = rope(gt, gh, gw, cfg.rope_axes, cfg.rope_theta, x.device)
        pctx = patch_ctx or PatchContext()
        pctx.extras.setdefault("img_tokens", img.shape[1])
        pctx.extras.setdefault("grid", (gt, gh, gw))
        img, context = point("hunyuan_video15.pre_blocks", (img, context), pctx)

        def double(block, hs, _i):
            return block(hs[0], hs[1], temb, mask, freqs)

        img, context = run_blocks("hunyuan_video15.double", (img, context), pctx, self.double_blocks, double)
        out = self.final_layer(img, temb)
        out = out.reshape(b, gt, gh, gw, cfg.out_channels, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7)
        return out.reshape(b, cfg.out_channels, t, h, w)


# --- files ---------------------------------------------------------------------------------------------------------------

_FORMATS = {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32", "I8": "int8",
            "U8": "uint8"}


@dataclass(frozen=True)
class HV15FileInfo:
    config: HV15Config
    prefix: str
    layout: str  # "fused" (Comfy-Org split files) | "split" (the release's separate q / k / v)
    storage: str
    variant: str
    metadata: dict


def _shape(v: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in (v.shape if hasattr(v, "shape") else v))


def inspect(path: str | Path) -> HV15FileInfo:
    """Header-only facts; refuses anything that is not a HunyuanVideo 1.5 DiT."""
    from collections import Counter

    from graft_core.loading.state_dict import read_header

    from graft_hunyuan_video.config import variant_of

    tensors, metadata = read_header(path)
    table, prefix = strip({k: v.shape for k, v in tensors.items()})
    if PROBE not in table or "byt5_in.fc1.weight" not in table:
        raise NotHunyuanVideo15(f"{Path(path).name}: no cond_type_embedding / byt5_in: not a HunyuanVideo 1.5 diffusion model")
    shapes = {k: _shape(v) for k, v in table.items()}
    cfg = config_from_shapes(shapes)
    layout = "split" if any(k.endswith(".img_attn_q.weight") for k in shapes) else "fused"
    weights = Counter(_FORMATS.get(info.dtype, info.dtype) for k, info in tensors.items()
                      if k.startswith(prefix + "double_blocks.") and k.endswith(".weight") and len(info.shape) == 2)
    storage = weights.most_common(1)[0][0] if weights else "unknown"
    meta = dict(metadata or {})
    return HV15FileInfo(cfg, prefix, layout, storage, variant_of(Path(path).name, meta, meanflow=cfg.meanflow, sr=cfg.super_resolution), meta)


def fuse_split(state: dict[str, Any]) -> dict[str, Any]:
    """The release's `img_attn_q/k/v` and `txt_attn_q/k/v` weights and biases concatenated into `*_attn_qkv` (plain float
    tensors only)."""
    out: dict[str, Any] = {}
    groups: dict[str, dict[str, Any]] = {}
    for key, value in state.items():
        stem, leaf = key.rsplit(".", 1)
        base, name = stem.rsplit(".", 1) if "." in stem else ("", stem)
        if name in _SPLIT_QKV:
            groups.setdefault(f"{base}.{name[:-2]}_qkv.{leaf}", {})[name[-1]] = value
            continue
        out[key] = value
    for fused, parts in groups.items():
        if set(parts) != {"q", "k", "v"}:
            raise NotHunyuanVideo15(f"{fused}: split attention weights are incomplete ({sorted(parts)})")
        if not all(isinstance(parts[p], torch.Tensor) and type(parts[p]) is torch.Tensor and parts[p].is_floating_point() for p in "qkv"):
            raise NotHunyuanVideo15(f"{fused}: quantised split q/k/v weights cannot be fused; use a file with fused qkv (Comfy-Org split files)")
        out[fused] = torch.cat([parts["q"], parts["k"], parts["v"]], dim=0)
    return out


def build(cfg: HV15Config) -> HunyuanVideo15DiT:
    from graft_core.loading.meta import empty_module

    return empty_module(lambda: HunyuanVideo15DiT(cfg))


def load_network(path: str | Path, *, device: str | torch.device = "cpu", compute_dtype: torch.dtype = torch.bfloat16,
                 storage: torch.dtype | None = None):
    """Build the DiT on meta from the file's shapes and assign its weights in their storage format (scaled fp8, int8,
    GGUF ... through `components.quant`). Returns `(model, info, report)`."""
    from graft_core.components.quant import read_quant_state
    from graft_core.loading.quant import load_quantized

    info = inspect(path)
    state, _ = strip(read_quant_state(path))
    if info.layout == "split":
        state = fuse_split(state)
    model = build(info.config)
    report = load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=storage)
    return model.eval().requires_grad_(False), info, report
