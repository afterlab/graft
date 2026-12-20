"""The Wan DiT (Wan-Video/Wan2.1 `wan/modules/model.py` and Wan2.2 `wan/modules/model.py`, Apache-2.0) through the shared
call sites (seam SM17).

Module and parameter names are the release's (`patch_embedding`, `text_embedding.0`, `time_projection.1`,
`blocks.N.self_attn.q`, `blocks.N.cross_attn.k_img`, `blocks.N.norm3`, `blocks.N.ffn.0`, `head.head`, `img_emb.proj.1`,
`img_emb.emb_pos`), so ComfyUI / release files, GGUF releases and reference-named LoRAs need no renaming. Every
variant is this one network: T2V (16 input channels), I2V and FLF2V (36: the noisy latent, a 4-channel frame mask and the
16-channel conditioning latent; Wan 2.1 adds a CLIP image projection `img_emb`, FLF2V its position table `emb_pos` for two
pictures), Wan 2.2 TI2V 5B (48 channels in and out, model time per token).

What changes against the reference, nothing else: attention calls `graft_core.components.attention.attention`; the block
loop runs through `graft_core.patches.run_blocks`. Norms, modulation and the residual stream are float32 as in the
reference (its autocast regions); linears and attention run in the compute dtype.

Patch points (model patches: VACE, Fun control): `wan.pre_blocks` gets the patchified tokens `[B, N, dim]`, `wan.blocks` is
the block loop (`wan.blocks.block.<i>.post` after block i), `wan.post_blocks` gets the tokens before the head. The patch
context's extras carry `e0` (the per-block modulation input), `context` (embedded text, image tokens first when there
are any), `context_img_len`, `freqs` (rotary cos / sin), `grid` (latent frames, rows, columns in tokens) and `seq_len`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan import config as C
from graft_core.patches import PatchContext, point, run_blocks

PRE, BLOCKS, POST = "wan.pre_blocks", "wan.blocks", "wan.post_blocks"
PATCH_POINTS = (PRE, BLOCKS, POST)
_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


@dataclass(frozen=True)
class WanConfig:
    """Network sizes (defaults: Wan 2.1 T2V 1.3B)."""

    dim: int = 1536
    in_dim: int = 16
    out_dim: int = 16
    ffn_dim: int = 8960
    num_layers: int = 30
    num_heads: int = 12
    text_dim: int = 4096
    freq_dim: int = 256
    patch: tuple[int, int, int] = C.PATCH
    cross_attn_norm: bool = True
    img_dim: int | None = None  # CLIP feature width of the image projection (Wan 2.1 I2V / FLF2V: 1280)
    img_pos: int | None = None  # FLF2V: image tokens of the position table (2 x 257)
    eps: float = 1e-6

    @property
    def model_type(self) -> str:
        if self.in_dim == 48:
            return "ti2v"
        if self.img_pos is not None:
            return "flf2v"
        if self.img_dim is not None:
            return "i2v"
        if self.in_dim > self.out_dim:
            return "i2v_a14b"
        return "t2v"

    @property
    def concat_channels(self) -> int:
        """Conditioning channels concatenated to the noisy latent (I2V / FLF2V: 4 mask + 16 latent)."""
        return max(0, self.in_dim - self.out_dim) if self.model_type != "ti2v" else 0


def config_from(header: dict[str, Any]) -> WanConfig:
    """Sizes from a header (network names, prefix stripped; values have `.shape` or are shapes; GGUF headers give the
    logical shapes)."""

    def shape(key: str) -> tuple[int, ...]:
        value = header[key]
        return tuple(int(d) for d in getattr(value, "shape", value))

    blocks = {int(k.split(".")[1]) for k in header if k.startswith("blocks.") and k.split(".")[1].isdigit()}
    if not blocks:
        raise ValueError("no blocks.* tensors")
    pe = shape("patch_embedding.weight")
    dim, in_dim, patch = pe[0], pe[1], tuple(pe[2:5])
    out = shape("head.head.weight")[0] // max(1, math.prod(patch))
    img_dim = shape("img_emb.proj.0.weight")[0] if "img_emb.proj.0.weight" in header else None
    img_pos = shape("img_emb.emb_pos")[1] if "img_emb.emb_pos" in header else None
    return WanConfig(dim=dim, in_dim=in_dim, out_dim=out, ffn_dim=shape("blocks.0.ffn.0.weight")[0], num_layers=max(blocks) + 1,
                     num_heads=max(1, dim // C.HEAD_DIM), text_dim=shape("text_embedding.0.weight")[1],
                     freq_dim=shape("time_embedding.0.weight")[1], patch=patch, cross_attn_norm="blocks.0.norm3.weight" in header,
                     img_dim=img_dim, img_pos=img_pos)


# -- helpers ---------------------------------------------------------------------------------------------------------

def _dtype_for(module: nn.Module, default: torch.dtype) -> torch.dtype:
    """The dtype a plain linear / conv takes (its float weight's); quantised modules take the compute dtype."""
    w = getattr(module, "weight", None)
    if type(module) in (nn.Linear, nn.Conv3d) and isinstance(w, torch.Tensor) and w.dtype in _FLOATS:
        return w.dtype
    return default


def _lin(module: nn.Module, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return module(x.to(_dtype_for(module, dtype)))


def _lin32(module: nn.Module, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """A linear of the reference's float32 regions (`float32_regions`): its input is not rounded to the compute dtype.
    A quantised module still takes the compute dtype."""
    own = getattr(module, "compute_dtype", None) if type(module) is not nn.Linear else module.weight.dtype
    return (module(x.float()) if own is torch.float32 else _lin(module, x, dtype)).float()


#: What the reference runs in float32 under autocast: the timestep path and the head. One timestep vector shifts and
#: scales every token of every block, so rounding it to bf16 is an error of the whole picture, not noise.
FLOAT32 = ("time_embedding.0", "time_embedding.2", "time_projection.1", "head.head")
#: Small tensors that keep the dtype the file stores (the network computes with them in float32).
STORED = ("modulation", "norm_q.weight", "norm_k.weight", "norm_k_img.weight", "norm3.weight", "norm3.bias",
          *(f"{name}.bias" for name in FLOAT32))


def float32_regions(model: nn.Module) -> None:
    """The linears of `FLOAT32` compute in float32 whatever dtype the file stores; quantised ones stay as they are."""
    from graft_core.loading.quant import CastLinear

    for name in FLOAT32:
        module = model.get_submodule(name)
        if type(module) is nn.Linear and module.weight.dtype in _FLOATS:
            cast = CastLinear(module.in_features, module.out_features, module.bias is not None, torch.float32)
            cast.weight, cast.bias = module.weight, module.bias
            parent, _, leaf = name.rpartition(".")
            setattr(model.get_submodule(parent), leaf, cast)
        elif isinstance(module, CastLinear):
            module.compute_dtype = torch.float32


def _layer_norm(x: torch.Tensor, eps: float, module: nn.Module | None = None) -> torch.Tensor:
    """LayerNorm in float32 (`module` gives the affine weight and bias when the release has them)."""
    w = b = None
    if isinstance(module, nn.LayerNorm) and module.elementwise_affine:
        w, b = module.weight.float(), (None if module.bias is None else module.bias.float())
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps)


def _rms_norm(x: torch.Tensor, module: nn.Module, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * module.weight.float()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self, self.eps)


def sinusoidal(dim: int, t: torch.Tensor) -> torch.Tensor:
    """The reference's timestep embedding: [cos, sin] of t / 10000^(i / half), float64 then float32."""
    half = dim // 2
    pos = t.reshape(-1).to(torch.float64)
    freqs = torch.pow(10000.0, -torch.arange(half, device=t.device, dtype=torch.float64).div(half))
    args = torch.outer(pos, freqs)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=1).float()


def rope_freqs(head_dim: int, grid: tuple[int, int, int], device: torch.device, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[N, head_dim / 2]` for a (frames, rows, columns) token grid: the head dim splits into a time part of
    `d - 4 (d // 6)` and height / width parts of `2 (d // 6)` each, positions 0.. along each axis (the reference's
    `rope_params` per part over adjacent channel pairs)."""
    f, h, w = grid
    parts = (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
    angles = []
    for size, n, view in zip(parts, (f, h, w), ((f, 1, 1), (1, h, 1), (1, 1, w))):
        inv = 1.0 / torch.pow(theta, torch.arange(0, size, 2, device=device, dtype=torch.float64) / size)
        a = torch.outer(torch.arange(n, device=device, dtype=torch.float64), inv)  # [n, size / 2]
        angles.append(a.view(*view, -1).expand(f, h, w, -1))
    ang = torch.cat(angles, dim=-1).reshape(f * h * w, head_dim // 2)
    return torch.cos(ang).float(), torch.sin(ang).float()


def apply_rope(x: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype | None = None) -> torch.Tensor:
    """Rotate adjacent channel pairs of `x [B, N, H, D]` (complex multiply, as the reference's `rope_apply`); the result
    is in `dtype` (default x's), so a float32 query or key is rounded once, after the rotation, as in the reference."""
    cos, sin = freqs
    xf = x.float().unflatten(-1, (-1, 2))
    a, b = xf[..., 0], xf[..., 1]
    cos, sin = cos[None, :, None, :], sin[None, :, None, :]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2).to(dtype or x.dtype)


# -- modules ---------------------------------------------------------------------------------------------------------

class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float):
        super().__init__()
        self.heads, self.eps = heads, eps
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        q = apply_rope(self.norm_q(_lin(self.q, x, dtype)).unflatten(-1, (self.heads, -1)), freqs, dtype)
        k = apply_rope(self.norm_k(_lin(self.k, x, dtype)).unflatten(-1, (self.heads, -1)), freqs, dtype)
        v = _lin(self.v, x, dtype).to(dtype).unflatten(-1, (self.heads, -1))
        out = attention(q, k, v, layout="bshd").flatten(2)
        return _lin(self.o, out, dtype)


class CrossAttention(nn.Module):
    """Text cross-attention; with `image` (Wan 2.1 I2V / FLF2V) a second attention over the CLIP tokens, added."""

    def __init__(self, dim: int, heads: int, eps: float, image: bool):
        super().__init__()
        self.heads, self.eps = heads, eps
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q, self.norm_k = RMSNorm(dim, eps), RMSNorm(dim, eps)
        if image:
            self.k_img, self.v_img = nn.Linear(dim, dim), nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor, img_len: int, dtype: torch.dtype) -> torch.Tensor:
        q = self.norm_q(_lin(self.q, x, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        ctx_img, ctx = context[:, :img_len], context[:, img_len:]
        k = self.norm_k(_lin(self.k, ctx, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        v = _lin(self.v, ctx, dtype).to(dtype).unflatten(-1, (self.heads, -1))
        out = attention(q, k, v, layout="bshd").flatten(2)
        if img_len and hasattr(self, "k_img"):
            ki = self.norm_k_img(_lin(self.k_img, ctx_img, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
            vi = _lin(self.v_img, ctx_img, dtype).to(dtype).unflatten(-1, (self.heads, -1))
            out = out + attention(q, ki, vi, layout="bshd").flatten(2)
        return _lin(self.o, out, dtype)


class WanBlock(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        d, eps = cfg.dim, cfg.eps
        self.eps = eps
        self.norm1 = nn.LayerNorm(d, eps, elementwise_affine=False)
        self.self_attn = SelfAttention(d, cfg.num_heads, eps)
        self.norm3 = nn.LayerNorm(d, eps, elementwise_affine=True) if cfg.cross_attn_norm else nn.Identity()
        self.cross_attn = CrossAttention(d, cfg.num_heads, eps, image=cfg.img_dim is not None)
        self.norm2 = nn.LayerNorm(d, eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(d, cfg.ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(cfg.ffn_dim, d))
        self.modulation = nn.Parameter(torch.zeros(1, 6, d))

    def forward(self, x: torch.Tensor, e0: torch.Tensor, context: torch.Tensor, img_len: int,
                freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        """`x [B, N, dim]` float32, `e0` `[B, 6, dim]` (one model time per item) or `[B, N, 6, dim]` (per token)."""
        mod = self.modulation.float()
        if e0.ndim == 4:
            e = [c.squeeze(2) for c in (mod.unsqueeze(0) + e0).chunk(6, dim=2)]
        else:
            e = list((mod + e0).chunk(6, dim=1))
        y = self.self_attn((_layer_norm(x, self.eps) * (1 + e[1]) + e[0]).to(dtype), freqs, dtype)
        x = x + y.float() * e[2]
        cross_in = _layer_norm(x, self.eps, self.norm3) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(cross_in.to(dtype), context, img_len, dtype).float()
        h = self.ffn[1](_lin(self.ffn[0], (_layer_norm(x, self.eps) * (1 + e[4]) + e[3]).to(dtype), dtype))
        return x + _lin(self.ffn[2], h, dtype).float() * e[5]


class Head(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.eps = cfg.eps
        self.norm = nn.LayerNorm(cfg.dim, cfg.eps, elementwise_affine=False)
        self.head = nn.Linear(cfg.dim, cfg.out_dim * math.prod(cfg.patch))
        self.modulation = nn.Parameter(torch.zeros(1, 2, cfg.dim))

    def forward(self, x: torch.Tensor, e: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`e` the time embedding `[B, dim]` or `[B, N, dim]`."""
        mod = self.modulation.float()
        if e.ndim == 3:
            shift, scale = (c.squeeze(2) for c in (mod.unsqueeze(0) + e.unsqueeze(2)).chunk(2, dim=2))
        else:
            shift, scale = (mod + e.unsqueeze(1)).chunk(2, dim=1)
        return _lin32(self.head, _layer_norm(x, self.eps) * (1 + scale) + shift, dtype)


class LayerNorm32(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _layer_norm(x, self.eps, self)


class ImageProjection(nn.Module):
    """`img_emb`: LayerNorm, Linear, GELU, Linear, LayerNorm over the CLIP tokens (FLF2V adds `emb_pos` for its two pictures)."""

    def __init__(self, img_dim: int, dim: int, pos: int | None):
        super().__init__()
        self.proj = nn.Sequential(LayerNorm32(img_dim), nn.Linear(img_dim, img_dim), nn.GELU(), nn.Linear(img_dim, dim), LayerNorm32(dim))
        if pos is not None:
            self.emb_pos = nn.Parameter(torch.zeros(1, pos, img_dim))

    def forward(self, clip: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        x = clip.float()
        if hasattr(self, "emb_pos"):
            x = x.reshape(-1, self.emb_pos.shape[1], x.shape[-1]) + self.emb_pos.float()
        x = self.proj[0](x)
        x = self.proj[2](_lin(self.proj[1], x.to(dtype), dtype).float())
        x = _lin(self.proj[3], x.to(dtype), dtype)
        return self.proj[4](x)


class WanModel(nn.Module):
    """The Wan DiT. `forward(x, t, context, clip=None)`: `x [B, in_dim, T, h, w]` (the noisy latent, with the I2V
    conditioning channels already concatenated), `t` the timestep in [0, 1000] per item `[B]` or per token `[B, N]`,
    `context [B, L, text_dim]` umT5 states (zero-padded to 512 here), `clip [B, n, img_dim]` CLIP tokens (I2V / FLF2V);
    returns the flow prediction `[B, out_dim, T, h, w]` float32."""

    block_type: type[WanBlock] = WanBlock

    def __init__(self, cfg: WanConfig = WanConfig()):
        super().__init__()
        self.config = cfg
        d = cfg.dim
        self.compute_dtype = torch.bfloat16
        self.patch_embedding = nn.Conv3d(cfg.in_dim, d, kernel_size=cfg.patch, stride=cfg.patch)
        self.text_embedding = nn.Sequential(nn.Linear(cfg.text_dim, d), nn.GELU(approximate="tanh"), nn.Linear(d, d))
        self.time_embedding = nn.Sequential(nn.Linear(cfg.freq_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 6))
        self.blocks = nn.ModuleList([self.block_type(cfg) for _ in range(cfg.num_layers)])
        self.head = Head(cfg)
        if cfg.img_dim is not None:
            self.img_emb = ImageProjection(cfg.img_dim, d, cfg.img_pos)
        self._rope: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def freqs(self, grid: tuple[int, int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (grid, str(device))
        hit = self._rope.get(key)
        if hit is None:
            if len(self._rope) > 8:
                self._rope.clear()
            hit = self._rope[key] = rope_freqs(self.config.dim // self.config.num_heads, grid, device)
        return hit

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                patch_ctx: PatchContext | None = None, **_unused: Any) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        b = x.shape[0]
        pe = self.patch_embedding
        tokens = pe(x.to(_dtype_for(pe, dt)))
        grid = tuple(int(n) for n in tokens.shape[2:])
        seq = math.prod(grid)
        tokens = tokens.flatten(2).transpose(1, 2).float()  # [B, N, dim]
        freqs = self.freqs(grid, tokens.device)

        t = torch.as_tensor(t, device=tokens.device).float()
        per_token = t.ndim == 2
        emb = sinusoidal(cfg.freq_dim, t.reshape(-1) if per_token else t.reshape(-1).expand(b) if t.numel() == 1 else t.reshape(b))
        e = _lin32(self.time_embedding[2], F.silu(_lin32(self.time_embedding[0], emb, dt)), dt)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt)
        if per_token:
            e, e0 = e.reshape(b, seq, -1), e0.reshape(b, seq, 6, cfg.dim)
        else:
            e0 = e0.unflatten(1, (6, cfg.dim))

        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt)
        img_len = 0
        if clip is not None and hasattr(self, "img_emb"):
            img = self.img_emb(clip, dt).to(ctx.dtype)
            if img.shape[0] != b:
                img = img.expand(b, -1, -1) if img.shape[0] == 1 else img
            img_len = img.shape[1]
            ctx = torch.cat([img, ctx], dim=1)
        ctx = ctx.to(dt)

        pctx = patch_ctx or PatchContext()
        pctx.extras.update(e0=e0, context=ctx, context_img_len=img_len, freqs=freqs, grid=grid, seq_len=seq)
        tokens = point(PRE, tokens, pctx)

        def run(block: WanBlock, h: torch.Tensor, _i: int) -> torch.Tensor:
            return block(h, e0, ctx, img_len, freqs, dt)

        tokens = run_blocks(BLOCKS, tokens, pctx, self.blocks, run)
        tokens = point(POST, tokens, pctx)
        out = self.head(tokens, e, dt)  # [B, N, out * prod(patch)]
        return unpatchify(out, grid, cfg.patch, cfg.out_dim)


def unpatchify(tokens: torch.Tensor, grid: tuple[int, int, int], patch: tuple[int, int, int], channels: int) -> torch.Tensor:
    """`[B, f h w, pt ph pw c]` -> `[B, c, f pt, h ph, w pw]` (the reference's einsum 'fhwpqrc->cfphqwr')."""
    b = tokens.shape[0]
    f, h, w = grid
    pt, ph, pw = patch
    x = tokens.reshape(b, f, h, w, pt, ph, pw, channels).permute(0, 7, 1, 4, 2, 5, 3, 6)
    return x.reshape(b, channels, f * pt, h * ph, w * pw)
