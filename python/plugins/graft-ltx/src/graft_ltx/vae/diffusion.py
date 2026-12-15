"""LTX-2.5 diffusion video decoder (the DiffVAE decoder): four deterministic neighbourhood-attention upsampling stages
build a context volume from the latents, then one denoising step (`x0` output, as shipped) turns noise plus that context into
patchified pixels. Original single-file key layout (fused `attn.qkv`, `type_emb`, `shared_adaln`).

Ported from diffusers (Apache-2.0) `ltx2_diffusion_decoder.py`; see SOURCE.md. Neighbourhood attention runs as a dense
masked attention through `graft_core.components.attention` for small grids and as compiled flex attention on CUDA for large
ones (the block-sparse exception recorded in attention.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention

from graft_ltx.vae.tiling import blend, tile_intervals

DENSE_MAX_TOKENS = 12288
_flex_cache: dict[Any, Any] = {}


def window_starts(n: int, k: int, device: torch.device) -> tuple[torch.Tensor, int]:
    """Per-position window start along one axis: centred, shifted inward at the borders (NATTEN's rule)."""
    k = min(k, n)
    return torch.clamp(torch.arange(n, device=device) - k // 2, 0, n - k), k


def dense_mask(t: int, h: int, w: int, kernel: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """`[N, N]` bool: query -> key allowed, from the per-axis windows."""
    parts = []
    for n, kern in zip((t, h, w), kernel):
        start, k = window_starts(n, kern, device)
        idx = torch.arange(n, device=device)
        parts.append((idx[None, :] >= start[:, None]) & (idx[None, :] < (start + k)[:, None]))
    mt, mh, mw = parts
    m = mt[:, None, None, :, None, None] & mh[None, :, None, None, :, None] & mw[None, None, :, None, None, :]
    return m.reshape(t * h * w, t * h * w)


def flex_attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid: tuple[int, int, int], kernel: tuple[int, int, int]):
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    t, h, w = grid
    kt, kh, kw = (min(a, b) for a, b in zip(kernel, grid))
    hw = h * w

    def mask_mod(b, hd, qi, ki):
        qt, qr = qi // hw, qi % hw
        qh, qw = qr // w, qr % w
        kt_, kr = ki // hw, ki % hw
        kh_, kw_ = kr // w, kr % w
        st = torch.clamp(qt - kt // 2, 0, t - kt)
        sh = torch.clamp(qh - kh // 2, 0, h - kh)
        sw = torch.clamp(qw - kw // 2, 0, w - kw)
        return ((kt_ >= st) & (kt_ < st + kt) & (kh_ >= sh) & (kh_ < sh + kh) & (kw_ >= sw) & (kw_ < sw + kw))

    n = t * hw
    key = (grid, kernel, str(q.device))
    mask = _flex_cache.get(key)
    if mask is None:
        mask = create_block_mask(mask_mod, B=None, H=None, Q_LEN=n, KV_LEN=n, device=q.device)
        _flex_cache.clear()
        _flex_cache[key] = mask
    fn = _flex_cache.get("fn")
    if fn is None:
        fn = torch.compile(flex_attention) if q.is_cuda else flex_attention
        _flex_cache["fn"] = fn
    return fn(q, k, v, block_mask=mask, scale=1.0)


def neighborhood_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kernel: tuple[int, int, int]) -> torch.Tensor:
    """q, k, v `[B, T, H, W, heads, head_dim]` (q already scaled): attention within each position's window."""
    b, t, h, w, heads, hd = q.shape
    n = t * h * w
    q, k, v = (a.reshape(b, n, heads, hd).transpose(1, 2) for a in (q, k, v))
    if n <= DENSE_MAX_TOKENS or not q.is_cuda:
        if n > DENSE_MAX_TOKENS * 4:
            raise g.Unsupported("the diffusion decoder needs a CUDA device for grids this large; use the convolutional decoder or tile")
        out = attention(q, k, v, mask=dense_mask(t, h, w, kernel, q.device), scale=1.0)
    else:
        out = flex_attend(q.contiguous(), k.contiguous(), v.contiguous(), (t, h, w), kernel)
    return out.transpose(1, 2).reshape(b, t, h, w, heads * hd)


def rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Absolute 3-D rotary embedding on `[B, T, H, W, heads, head_dim]`, head_dim split (t, h, w)."""
    hd = x.shape[-1]
    dim_t = (hd // 4) // 2 * 2
    dim_hw = (hd - dim_t) // 2
    if dim_hw % 2:
        dim_t -= 2
        dim_hw = (hd - dim_t) // 2
    sizes = (dim_t, dim_hw, dim_hw)
    out, at = [], 0
    for axis, dim in enumerate(sizes):
        part = x[..., at:at + dim]
        at += dim
        n = x.shape[1 + axis]
        inv = (1.0 / base ** (torch.arange(0, dim, 2, dtype=torch.float64, device=x.device) / dim)).float()
        ang = torch.arange(n, dtype=torch.float32, device=x.device)[:, None] * inv[None, :]
        shape = [1, 1, 1, 1, 1, inv.shape[0]]
        shape[1 + axis] = n
        ang = ang.reshape(shape)
        pairs = part.reshape(*part.shape[:-1], dim // 2, 2)
        even, odd = pairs[..., 0].float(), pairs[..., 1].float()
        rot = torch.stack([even * ang.cos() - odd * ang.sin(), even * ang.sin() + odd * ang.cos()], dim=-1)
        out.append(rot.reshape(part.shape).to(x.dtype))
    return torch.cat(out, dim=-1)


class Attention(nn.Module):
    def __init__(self, dim: int, kernel: tuple[int, int, int], head_dim: int):
        super().__init__()
        self.heads, self.head_dim, self.kernel = dim // head_dim, head_dim, tuple(kernel)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(head_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h, w, _ = x.shape
        shape = (b, t, h, w, self.heads, self.head_dim)
        q, k, v = (a.view(shape) for a in self.qkv(x).chunk(3, dim=-1))
        q = rope(self.q_norm(q) * self.head_dim ** -0.5)
        k = rope(self.k_norm(k))
        return self.proj(neighborhood_attention(q, k, v, self.kernel))


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


def hidden_dim(dim: int, ratio: float = 4.0) -> int:
    return (int(dim * ratio) + 15) // 16 * 16


class Block(nn.Module):
    def __init__(self, dim: int, kernel: tuple[int, int, int], head_dim: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.attn = Attention(dim, kernel, head_dim)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.mlp = SwiGLU(dim, hidden_dim(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class DiffBlock(nn.Module):
    """The stage-5 block: context injected through `context_proj`, scale/shift from the shared AdaLN plus a per-block table."""

    def __init__(self, dim: int, kernel: tuple[int, int, int], context: int, head_dim: int, chunks: int = 7):
        super().__init__()
        self.context_proj = nn.Linear(context, dim)
        self.scale_shift_table = nn.Parameter(torch.zeros(chunks, dim))
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.attn = Attention(dim, kernel, head_dim)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.mlp = SwiGLU(dim, hidden_dim(dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor, mod: tuple[torch.Tensor, ...]) -> torch.Tensor:
        scale_a, shift_a, _, scale_m, shift_m, _, _ = [mod[i] + self.scale_shift_table[i].view(1, 1, 1, 1, -1) for i in range(7)]
        x = x + self.context_proj(context)
        x = x + self.attn(self.norm1(x) * (1 + scale_a) + shift_a)
        return x + self.mlp(self.norm2(x) * (1 + scale_m) + shift_m)


class PixelShuffleUp(nn.Module):
    def __init__(self, cin: int, stride: tuple[int, int, int], reduction: int):
        super().__init__()
        self.stride = tuple(stride)
        out = math.prod(self.stride) * cin // reduction
        self.out_channels = out // math.prod(self.stride)
        self.proj = nn.Linear(cin, out)

    def forward(self, x: torch.Tensor, drop_leading_frame: bool = True) -> torch.Tensor:
        b, t, h, w, _ = x.shape
        st, sh, sw = self.stride
        x = self.proj(x).reshape(b, t, h, w, self.out_channels, st, sh, sw).permute(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(b, t * st, h * sh, w * sw, self.out_channels)
        return x[:, 1:] if st == 2 and drop_leading_frame else x


class TimestepMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        half = 128
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        emb = t.float()[:, None] * freqs[None]
        emb = torch.cat([emb.cos(), emb.sin()], dim=-1)  # flip_sin_to_cos
        return self.mlp(emb.to(dtype))


class AdaLN(nn.Module):
    def __init__(self, dim: int, t_dim: int, chunks: int = 7):
        super().__init__()
        self.chunks = chunks
        self.proj = nn.Linear(t_dim, chunks * dim)

    def forward(self, t_emb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(c[:, None, None, None, :] for c in self.proj(F.silu(t_emb)).chunk(self.chunks, dim=-1))


def patchify(x: torch.Tensor, p: int) -> torch.Tensor:
    b, c, f, h, w = x.shape
    x = x.reshape(b, c, f, h // p, p, w // p, p).permute(0, 1, 6, 4, 2, 3, 5)
    return x.reshape(b, c * p * p, f, h // p, w // p)


def unpatchify(x: torch.Tensor, p: int) -> torch.Tensor:
    b, c, f, h, w = x.shape
    x = x.reshape(b, c // (p * p), p, p, f, h, w).permute(0, 1, 4, 5, 3, 6, 2)
    return x.reshape(b, c // (p * p), f, h * p, w * p)


class DiffusionDecoder(nn.Module):
    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        ch, depths, kernels = cfg["stage_channels"], cfg["stage_depths"], [tuple(k) for k in cfg["stage_kernels"]]
        head_dim, patch = int(cfg["head_dim"]), int(cfg["patch_size"])
        self.patch, self.scale = patch, float(cfg["timestep_scale_multiplier"])
        self.stage5_kernel = tuple(cfg["stage5_kernel"])
        self.pad = (kernels[0][0] // 2) * 2
        self.type_emb = nn.Parameter(torch.zeros(int(cfg["in_channels"])))
        self.conv_in = nn.Linear(int(cfg["in_channels"]), ch[0])
        self.det_stages = nn.ModuleList([nn.ModuleList([Block(ch[i], kernels[i], head_dim) for _ in range(depths[i])])
                                         for i in range(4)])
        self.upsamples = nn.ModuleList([PixelShuffleUp(ch[i], tuple(cfg["upsamples"][i][0]), int(cfg["upsamples"][i][1]))
                                        for i in range(4)])
        t_dim = int(cfg["t_emb_dim"])
        self.t_embedder = TimestepMLP(t_dim)
        self.conv_in_x_t = nn.Linear(3 * patch * patch, ch[4])
        self.shared_adaln = AdaLN(ch[4], t_dim)
        self.diff_blocks = nn.ModuleList([DiffBlock(ch[4], self.stage5_kernel, ch[4], head_dim) for _ in range(depths[4])])
        self.norm_out = nn.RMSNorm(ch[4], eps=1e-6)
        self.conv_out = nn.Linear(ch[4], 3 * patch * patch)

    def stages_1_to_3(self, z: torch.Tensor) -> torch.Tensor:
        if self.pad:
            z = torch.cat([z, z[:, :, -1:].expand(-1, -1, self.pad, -1, -1)], dim=2)
        x = self.conv_in(z.permute(0, 2, 3, 4, 1) + self.type_emb.to(z.dtype))
        for blocks, up in zip(self.det_stages[:3], self.upsamples[:3]):
            for block in blocks:
                x = block(x)
            x = up(x)
        return x

    def stage_4(self, x: torch.Tensor, drop_leading_frame: bool = True, crop_trailing_ghost: bool = True) -> torch.Tensor:
        for block in self.det_stages[3]:
            x = block(x)
        x = self.upsamples[3](x, drop_leading_frame=drop_leading_frame)
        if crop_trailing_ghost and self.pad:
            x = x[:, : -self.pad * 8]
        return x

    def diffusion_step(self, context: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        """One stage-5 step at t = 1 (the x0 prediction is the output): pixels `[B, 3, F, H, W]`."""
        t = torch.full((context.shape[0],), 1.0 * self.scale, device=context.device)
        mod = self.shared_adaln(self.t_embedder(t, context.dtype))
        x = self.conv_in_x_t(patchify(x_t, self.patch).permute(0, 2, 3, 4, 1))
        for block in self.diff_blocks:
            x = block(x, context, mod)
        x = self.conv_out(self.norm_out(x)).permute(0, 4, 1, 2, 3).contiguous()
        return unpatchify(x, self.patch)

    def noise(self, shape: tuple[int, ...], like: torch.Tensor, seed: int) -> torch.Tensor:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(like.device, like.dtype)

    def forward(self, z: torch.Tensor, seed: int = 0, check: Callable | None = None) -> torch.Tensor:
        ctx = self.stage_4(self.stages_1_to_3(z))
        shape = (z.shape[0], 3, ctx.shape[1], ctx.shape[2] * self.patch, ctx.shape[3] * self.patch)
        return self.diffusion_step(ctx, self.noise(shape, z, seed))

    @torch.no_grad()
    def tiled(self, z: torch.Tensor, *, tile: tuple[int, int, int], stride: tuple[int, int, int], seed: int = 0,
              check: Callable | None = None) -> torch.Tensor:
        """Stages 1-3 on the whole latent, stage 4 and the diffusion step per overlapping tile (tile/stride in pixel
        frames, pixels, pixels), seams blended linearly."""
        b = z.shape[0]
        p = self.patch
        up_t, up_h, up_w = self.upsamples[3].stride
        scale = (up_t, up_h * p, up_w * p)
        tl = [max(a // s, 1) for a, s in zip(tile, scale)]
        st = [max(a // s, 1) for a, s in zip(stride, scale)]
        minimum = [max(k4, -(-k5 // s)) for k4, k5, s in zip(self.det_stages[3][0].attn.kernel, self.stage5_kernel, (up_t, up_h, up_w))]
        feats = self.stages_1_to_3(z)
        ghost = self.pad * 4
        frames, height, width = feats.shape[1] - ghost, feats.shape[2], feats.shape[3]
        t_tiles = tile_intervals(frames, tl[0], st[0], minimum[0])
        h_tiles = tile_intervals(height, tl[1], st[1], minimum[1])
        w_tiles = tile_intervals(width, tl[2], st[2], minimum[2])
        blend_f, blend_h, blend_w = (tl[0] - st[0]) * scale[0], (tl[1] - st[1]) * scale[1], (tl[2] - st[2]) * scale[2]
        groups = []
        for t0, t1 in t_tiles:
            origin, trailing = t0 == 0, t1 == frames
            rows = []
            for h0, h1 in h_tiles:
                row = []
                for w0, w1 in w_tiles:
                    ctx = self.stage_4(feats[:, t0: feats.shape[1] if trailing else t1, h0:h1, w0:w1], drop_leading_frame=origin,
                                       crop_trailing_ghost=trailing)
                    shape = (b, 3, ctx.shape[1], ctx.shape[2] * p, ctx.shape[3] * p)
                    row.append(self.diffusion_step(ctx, self.noise(shape, z, seed + t0 * 1009 + h0 * 917 + w0 * 131)))
                    if check is not None:
                        check()
                rows.append(row)
            out_rows = []
            for i, row in enumerate(rows):
                out_row = []
                for j, tl_ in enumerate(row):
                    if i > 0:
                        tl_ = blend(rows[i - 1][j], tl_, blend_h, 3)
                    if j > 0:
                        tl_ = blend(row[j - 1], tl_, blend_w, 4)
                    keep_h = st[1] * scale[1] if i < len(rows) - 1 else tl_.shape[3]
                    keep_w = st[2] * scale[2] if j < len(row) - 1 else tl_.shape[4]
                    out_row.append(tl_[:, :, :, :keep_h, :keep_w])
                out_rows.append(torch.cat(out_row, dim=4))
            groups.append(torch.cat(out_rows, dim=3))
        result = []
        for k, grp in enumerate(groups):
            if k > 0:
                grp = blend(groups[k - 1], grp, blend_f, 2)
            if k < len(groups) - 1:
                grp = grp[:, :, : st[0] * scale[0] - (1 if k == 0 and scale[0] == 2 else 0)]
            result.append(grp)
        return torch.cat(result, dim=2)


def config_from(meta_config: dict[str, Any], shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """The decoder config: the file's `vae.decoder` block, else read from the shapes."""
    dec = dict((meta_config.get("vae") or {}).get("decoder") or {})
    dec.setdefault("in_channels", shapes["decoder.conv_in.weight"][1])
    dec.setdefault("patch_size", 4)
    dec.setdefault("head_dim", 64)
    dec.setdefault("stage_channels", [2048, 1024, 512, 512, 256])
    dec.setdefault("stage_depths", [4, 6, 4, 2, 8])
    dec.setdefault("stage_kernels", [[3, 7, 7], [3, 7, 7], [3, 5, 5], [3, 5, 5], [11, 11, 11]])
    dec.setdefault("upsamples", [[[1, 2, 2], 2], [[2, 1, 1], 2], [[2, 2, 2], 1], [[2, 2, 2], 2]])
    dec.setdefault("stage5_kernel", [11, 11, 11])
    dec.setdefault("timestep_scale_multiplier", 1000.0)
    dec.setdefault("t_emb_dim", shapes["decoder.shared_adaln.proj.weight"][1])
    out = (meta_config.get("vae") or {})
    if out.get("model_output_type", "x0") != "x0" or int(dec.get("default_num_inference_steps", 1)) != 1:
        raise g.Unsupported("only the single-step x0 diffusion decoder (as shipped) is supported")
    return dec
