"""The SenseNova U1.6 network (NEO-unify 8B-MoT), ported from the release's modeling_qwen3.py, modeling_neo_vit.py and
modeling_fm_modules.py (OpenSenseNova/SenseNova-U1 at 79389c58, Apache-2.0; SOURCE.md). Module names are the release's, so
the release's single files, its shards and the ComfyUI repacks load as stored.

- `language_model`: Qwen3-8B (42 layers, width 4096, 32 query / 8 KV heads of 128, rope theta 5e6) as a mixture of
  transformers: every layer holds the understanding weights (`q_proj`, `mlp`, `input_layernorm`, ...) and the generation
  weights (`*_mot_gen`). A call runs one set for all its tokens: text and the pictures read in (understanding) or the
  picture being made (generation), as the release does (it refuses mixed calls). Each head splits into a time half (64,
  RMS norm and 1-D rope at theta 5e6 on the token's t index) and a space half (64, its own RMS norm, then 32 + 32 with rope
  at theta 1e4 on the row and the column).
- `vision_model` / `fm_modules.vision_model_mot_gen`: the NEO vision embedding: a 16-pixel patch convolution, GELU, a 2-D
  rope (theta 1e4, float32) on its 1024 features, a 2 x 2 convolution into the language model's width.
- `fm_modules`: the timestep and noise-scale embedders (sinusoidal 256 -> MLP) and the pixel head (`fm_head`, two
  convolutions with pixel shuffles: one token to 32 x 32 x 3 pixels).

Attention is torch's SDPA: the prefix with the release's block-causal mask (the tokens of one picture see each other), the
picture being made against the cached prefix without a mask. Batch rows may have prefixes of their own lengths (the CFG
branches): projections run batched, attention per row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.families.sensenova_u16 import config as C

PREFIX = "language_model.model."
_MASK_ROWS = 2048  # query rows per masked attention call (the block-causal prefix), so its mask and scores stay small


@dataclass(frozen=True)
class NetConfig:
    vocab: int = 151936
    hidden: int = 4096
    layers: int = 42
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    mlp: int = 12288
    vision: int = 1024  # the NEO patch embedding's width
    eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    rope_theta_hw: float = 10_000.0
    vision_theta: float = 10_000.0
    vision_positions: int = 10_000
    pixel_hidden: int = 1024  # the pixel head's first convolution


def config_from(shapes: dict[str, tuple[int, ...]]) -> NetConfig:
    """The sizes of a file's network from its tensor shapes (names without a prefix); KeyError for another file."""
    vocab, hidden = shapes[PREFIX + "embed_tokens.weight"][:2]
    head_dim = 2 * shapes[PREFIX + "layers.0.self_attn.q_norm.weight"][0]
    layers = 1 + max(int(k[len(PREFIX):].split(".")[1]) for k in shapes if k.startswith(PREFIX + "layers."))
    return NetConfig(vocab=int(vocab), hidden=int(hidden), layers=layers, heads=shapes[PREFIX + "layers.0.self_attn.q_proj.weight"][0] // head_dim,
                     kv_heads=shapes[PREFIX + "layers.0.self_attn.k_proj.weight"][0] // head_dim, head_dim=head_dim,
                     mlp=shapes[PREFIX + "layers.0.mlp.gate_proj.weight"][0], vision=shapes["vision_model.embeddings.patch_embedding.weight"][0],
                     pixel_hidden=shapes["fm_modules.fm_head.conv1.weight"][0])


# -- the language model ---------------------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Qwen3's RMS norm: float32 statistics, the weight times the input-dtype result."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(dtype)


class MLP(nn.Module):
    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def inv_freq(dim: int, theta: float) -> torch.Tensor:
    """The release's frequencies of a rotary part of `dim` features: computed for twice the width and every other one kept
    (`_rope_init_fn_keep_freq_range`)."""
    full = 1.0 / (theta ** (torch.arange(0, 2 * dim, 2, dtype=torch.int64).float() / (2 * dim)))
    return full[::2]


def rope_tables(cfg: NetConfig, indexes: torch.Tensor, dtype: torch.dtype) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    """cos / sin of the time part (head_dim / 2 features) and the row and column parts (head_dim / 4 each) for `indexes`
    `[3, S]` (t, h, w) or `[B, 3, S]`: each `[1 or B, S, dim]` in `dtype`, computed in float32."""
    idx = indexes if indexes.dim() == 3 else indexes.unsqueeze(0)
    out = []
    for axis, (dim, theta) in enumerate(((cfg.head_dim // 2, cfg.rope_theta), (cfg.head_dim // 4, cfg.rope_theta_hw), (cfg.head_dim // 4, cfg.rope_theta_hw))):
        freqs = idx[:, axis, :, None].float() * inv_freq(dim, theta).to(idx.device)[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        out.append((emb.cos().to(dtype), emb.sin().to(dtype)))
    return tuple(out)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, scale: float) -> torch.Tensor:
    """SDPA with grouped KV heads; a boolean `mask` `[S_q, S_k]` (True = attend) in bands of query rows."""
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    if mask is None:
        return F.scaled_dot_product_attention(q, k, v, scale=scale)
    rows = []
    for start in range(0, q.shape[2], _MASK_ROWS):
        part = slice(start, start + _MASK_ROWS)
        rows.append(F.scaled_dot_product_attention(q[:, :, part], k, v, attn_mask=mask[part], scale=scale))
    return torch.cat(rows, dim=2)


class Attention(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        h, q, kv, half = cfg.hidden, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim, cfg.head_dim // 2
        for sfx in ("", "_mot_gen"):
            setattr(self, "q_proj" + sfx, nn.Linear(h, q, bias=False))
            setattr(self, "k_proj" + sfx, nn.Linear(h, kv, bias=False))
            setattr(self, "v_proj" + sfx, nn.Linear(h, kv, bias=False))
            setattr(self, "o_proj" + sfx, nn.Linear(q, h, bias=False))
            for norm in ("q_norm", "q_norm_hw", "k_norm", "k_norm_hw"):
                name = norm.replace("_hw", "_hw" + sfx) if "_hw" in norm else norm + sfx
                setattr(self, name, RMSNorm(half, cfg.eps))

    def _heads(self, x: torch.Tensor, proj: nn.Module, norm_t: nn.Module, norm_hw: nn.Module, heads: int, rope: tuple) -> torch.Tensor:
        b, s, _ = x.shape
        y = proj(x).view(b, s, heads, self.cfg.head_dim)
        t, hw = y.chunk(2, dim=-1)
        t, hw = norm_t(t).transpose(1, 2), norm_hw(hw).transpose(1, 2)
        h, w = hw.chunk(2, dim=-1)
        (ct, st), (ch, sh), (cw, sw) = rope
        return torch.cat((_rope(t, ct, st), _rope(h, ch, sh), _rope(w, cw, sw)), dim=-1)

    def forward(self, x: torch.Tensor, rope: tuple, past: list | None, mask: torch.Tensor | None, gen: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`x` [B, S, hidden]; `past`: per batch row the cached (k, v) [1, kv_heads, P, head_dim] it attends before its own
        tokens, or None. Returns the output and this call's k (after rope) and v, [B, kv_heads, S, head_dim]."""
        s = "_mot_gen" if gen else ""
        cfg = self.cfg
        q = self._heads(x, getattr(self, "q_proj" + s), getattr(self, "q_norm" + s), getattr(self, "q_norm_hw" + s), cfg.heads, rope)
        k = self._heads(x, getattr(self, "k_proj" + s), getattr(self, "k_norm" + s), getattr(self, "k_norm_hw" + s), cfg.kv_heads, rope)
        b, n, _ = x.shape
        v = getattr(self, "v_proj" + s)(x).view(b, n, cfg.kv_heads, cfg.head_dim).transpose(1, 2)
        scale = cfg.head_dim ** -0.5
        if past is None:
            out = attend(q, k, v, mask, scale)
        else:
            rows = []
            for i, (pk, pv) in enumerate(past):
                keys = k[i:i + 1] if pk is None else torch.cat((pk, k[i:i + 1]), dim=2)
                values = v[i:i + 1] if pv is None else torch.cat((pv, v[i:i + 1]), dim=2)
                rows.append(attend(q[i:i + 1], keys, values, mask, scale))
            out = torch.cat(rows)
        out = out.transpose(1, 2).reshape(b, n, cfg.heads * cfg.head_dim)
        return getattr(self, "o_proj" + s)(out), k, v


class DecoderLayer(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg.hidden, cfg.mlp)
        self.mlp_mot_gen = MLP(cfg.hidden, cfg.mlp)
        for name in ("input_layernorm", "input_layernorm_mot_gen", "post_attention_layernorm", "post_attention_layernorm_mot_gen"):
            setattr(self, name, RMSNorm(cfg.hidden, cfg.eps))

    def forward(self, x: torch.Tensor, rope: tuple, past: list | None, mask: torch.Tensor | None, gen: bool):
        s = "_mot_gen" if gen else ""
        out, k, v = self.self_attn(getattr(self, "input_layernorm" + s)(x), rope, past, mask, gen)
        x = x + out
        x = x + getattr(self, "mlp" + s)(getattr(self, "post_attention_layernorm" + s)(x))
        return x, k, v


class Decoder(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab, cfg.hidden)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.hidden, cfg.eps)
        self.norm_mot_gen = RMSNorm(cfg.hidden, cfg.eps)


class LanguageModel(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.model = Decoder(cfg)
        self.lm_head = nn.Linear(cfg.hidden, cfg.vocab, bias=False)


# -- pictures in and out --------------------------------------------------------------------------------------

def grid_positions(grids: list[tuple[int, int]], device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Column and row of every cell of each (h, w) grid, row-major, the grids one after another."""
    xs, ys = [], []
    for h, w in grids:
        idx = torch.arange(h * w, device=device)
        xs.append(idx % w)
        ys.append(idx // w)
    return torch.cat(xs), torch.cat(ys)


def _rope_1d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """The vision embedding's rope: interleaved pairs (0::2, 1::2)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class VisionEmbeddings(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embedding = nn.Conv2d(3, cfg.vision, kernel_size=C.PATCH, stride=C.PATCH)
        self.dense_embedding = nn.Conv2d(cfg.vision, cfg.hidden, kernel_size=C.MERGE, stride=C.MERGE)

    def forward(self, pixels: torch.Tensor, grids: list[tuple[int, int]]) -> torch.Tensor:
        """`pixels` [N, 3 x 16 x 16] (the patches of each picture, row-major on its 16-pixel grid `grids[i]`) -> [N / 4,
        hidden], the tokens of each picture row-major on its 32-pixel grid."""
        cfg = self.cfg
        x = F.gelu(self.patch_embedding(pixels.view(-1, 3, C.PATCH, C.PATCH))).view(-1, cfg.vision)
        half = cfg.vision // 2
        freqs = torch.outer(torch.arange(cfg.vision_positions, dtype=torch.float32),
                            1.0 / (cfg.vision_theta ** (torch.arange(0, half, 2, dtype=torch.float32) / half))).to(x.device)
        cols, rows = grid_positions(grids, x.device)
        xf = x.float()
        x = torch.cat((_rope_1d(xf[:, :half], freqs.cos()[cols], freqs.sin()[cols]), _rope_1d(xf[:, half:], freqs.cos()[rows], freqs.sin()[rows])),
                      dim=-1).to(self.patch_embedding.weight.dtype)
        out, at = [], 0
        for h, w in grids:
            part = x[at:at + h * w].view(1, h, w, -1).permute(0, 3, 1, 2)
            out.append(self.dense_embedding(part).permute(0, 2, 3, 1).reshape(-1, cfg.hidden))
            at += h * w
        return torch.cat(out)


class VisionModel(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.embeddings = VisionEmbeddings(cfg)


class TimestepEmbedder(nn.Module):
    """Sinusoidal features of a scalar (cos then sin, 256) through a two-layer MLP."""

    def __init__(self, hidden: int, freq: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.freq = freq

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class PixelHead(nn.Module):
    """The release's `ConvDecoder`: tokens [B, hidden, h, w] -> pixels [B, 3, 32 h, 32 w] (pixel shuffle 2, conv, GELU,
    pixel shuffle 2, conv to 192, pixel shuffle 8)."""

    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden // 4, inner, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(inner // 4, 3 * 8 * 8, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(F.pixel_shuffle(x, 2)))
        return F.pixel_shuffle(self.conv2(F.pixel_shuffle(x, 2)), 8)


# -- the whole model ------------------------------------------------------------------------------------------

class Cache:
    """The keys and values of one sequence, per layer: [1, kv_heads, length, head_dim]."""

    def __init__(self, layers: int):
        self.k: list[torch.Tensor | None] = [None] * layers
        self.v: list[torch.Tensor | None] = [None] * layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else int(self.k[0].shape[2])

    def append(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k[layer] = k if self.k[layer] is None else torch.cat((self.k[layer], k), dim=2)
        self.v[layer] = v if self.v[layer] is None else torch.cat((self.v[layer], v), dim=2)


class SenseNovaU16(nn.Module):
    def __init__(self, cfg: NetConfig):
        super().__init__()
        self.cfg = cfg
        self.language_model = LanguageModel(cfg)
        self.vision_model = VisionModel(cfg)
        self.fm_modules = nn.ModuleDict({
            "vision_model_mot_gen": VisionModel(cfg),
            "timestep_embedder": TimestepEmbedder(cfg.hidden),
            "noise_scale_embedder": TimestepEmbedder(cfg.hidden),
            "fm_head": PixelHead(cfg.hidden, cfg.pixel_hidden),
        })

    @property
    def dtype(self) -> torch.dtype:
        return self.language_model.model.norm.weight.dtype

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """Token ids [B, S] -> embeddings [B, S, hidden] in the compute dtype."""
        return self.language_model.model.embed_tokens(ids).to(self.dtype)

    def see(self, pixels: torch.Tensor, grids: list[tuple[int, int]], *, gen: bool = False) -> torch.Tensor:
        """Patches -> tokens through the understanding (input pictures) or the generation vision embedding."""
        vision = self.fm_modules["vision_model_mot_gen"] if gen else self.vision_model
        return vision.embeddings(pixels.to(self.dtype), grids)

    def run(self, x: torch.Tensor, indexes: torch.Tensor, *, gen: bool, caches: list[Cache] | None = None, update: bool = False,
            mask: torch.Tensor | None = None, check: Any = None) -> torch.Tensor:
        """Every layer over `x` [B, S, hidden] at `indexes` ([3, S] or [B, 3, S]): row i attends what `caches[i]` holds,
        then its own tokens (all of them, or as `mask` [S, P + S] allows); `update` appends this call's keys to the caches.
        Returns the final norm's output (the generation one with `gen`)."""
        model = self.language_model.model
        rope = rope_tables(self.cfg, indexes, x.dtype)
        for i, layer in enumerate(model.layers):
            if check is not None:
                check()
            past = None if caches is None else [(c.k[i], c.v[i]) for c in caches]
            x, k, v = layer(x, rope, past, mask, gen)
            if update and caches is not None:
                for row, cache in enumerate(caches):
                    cache.append(i, k[row:row + 1], v[row:row + 1])
        return (model.norm_mot_gen if gen else model.norm)(x)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.language_model.lm_head(hidden)

    def time_embedding(self, t: torch.Tensor, count: int, scale: float) -> torch.Tensor:
        """The timestep and noise-scale embeddings of one step for `count` tokens [count, hidden] (the release's order: the
        timestep embedding, then the noise-scale one added)."""
        tt = t.reshape(1).expand(count)
        emb = self.fm_modules["timestep_embedder"](tt)
        return emb + self.fm_modules["noise_scale_embedder"](torch.full_like(tt, scale / C.NOISE_MAX))

    def pixels(self, hidden: torch.Tensor, token_h: int, token_w: int) -> torch.Tensor:
        """Generation hidden states [B, h w, hidden] -> the x prediction as 32 x 32 patches [B, h w, 32 x 32 x 3]
        (channels last in a patch)."""
        b = hidden.shape[0]
        grid = hidden.view(b, token_h, token_w, -1).permute(0, 3, 1, 2).contiguous()
        out = self.fm_modules["fm_head"](grid)
        p = C.TOKEN_PIXELS
        return out.view(b, 3, token_h, p, token_w, p).permute(0, 2, 4, 3, 5, 1).reshape(b, token_h * token_w, p * p * 3)


def block_causal(t: torch.Tensor, past: int = 0) -> torch.Tensor:
    """The release's mask of a prefix [S, past + S] (True = attend): every earlier token, and every token of the same t index
    (the tokens of one picture see each other)."""
    s = t.shape[0]
    rows = torch.arange(s, device=t.device)
    own = (t[None, :] == t[:, None]) | (rows[None, :] <= rows[:, None])
    return torch.cat((torch.ones(s, past, dtype=torch.bool, device=t.device), own), dim=1)
