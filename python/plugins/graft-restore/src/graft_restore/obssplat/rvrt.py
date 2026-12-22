# SPDX-License-Identifier: Apache-2.0
# Adapted from latrixlabs/obs-splat (Apache-2.0); see SOURCE.md.
"""RVRT-128 encoder with IART alignment (Liang et al. 2022), from `obssplat/models/encoders/rvrt/` (model.py, layers.py,
deform_attn.py), its pure-PyTorch path.

Two rounds of backward + forward propagation over clips of two frames with guided deformable attention; RAFT flows come from outside
(no SpyNet), no upsampler (`conv_before_upsampler` maps to the feature width), IART-aligned features feed the offset network, GELU is the
tanh approximation. Tensors are channels-last `[B, D, H, W, C]`; window attention runs through `scaled_dot_product_attention` with the
relative position bias (and the shifted-window mask) as an additive mask. The deformable attention always runs in FP32.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from graft_restore.obssplat.iart import ImplicitWarp
from graft_restore.obssplat.raft import ClipFlows

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MODULES = ("backward_1", "forward_1", "backward_2", "forward_2")
CHUNK_PIXELS = 8192  # above N·H·W queries the deformable attention streams (no gradient)


@dataclass(frozen=True)
class RVRTConfig:
    dim: int = 90
    num_blocks: tuple[int, int, int] = (2, 4, 2)  # feat_extract, propagation backbones, reconstruction
    depths: tuple[int, int, int] = (2, 2, 2)
    heads: int = 6
    window: tuple[int, int, int] = (2, 8, 8)
    mlp_ratio: float = 2.0
    gda_heads: int = 12
    gda_groups: int = 12
    gda_window: tuple[int, int] = (3, 3)
    clip: int = 2
    max_residue: float = 10.0
    out_channels: int = 64
    gelu: str = "tanh"
    relpos: str = "per_head"
    align: str = "warp"
    iart_heads: int = 3


# ObsSplat's encoder: width 128, head dim 32, IART alignment
RVRT128_IART = RVRTConfig(dim=128, heads=4, gda_heads=8, gda_groups=16, align="iart", iart_heads=4)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int, out: int | None = None, gelu: str = "tanh"):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate=gelu)
        self.fc2 = nn.Linear(hidden, out or dim)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None, norm: nn.Module | None = None) -> torch.Tensor:
        if norm is not None:
            x = norm(x)
        out = self.fc2(self.act(self.fc1(x)))
        return out if residual is None else residual + out


def window_size_for(size: tuple[int, ...], window: tuple[int, ...], shift: tuple[int, ...]):
    """RVRT's `get_window_size`: dimensions not larger than the window use one window, no shift."""
    use_window, use_shift = list(window), list(shift)
    for i, s in enumerate(size):
        if s <= window[i]:
            use_window[i], use_shift[i] = s, 0
    return tuple(use_window), tuple(use_shift)


def window_partition(x: torch.Tensor, window: tuple[int, int, int]) -> torch.Tensor:
    b, d, h, w, c = x.shape
    x = x.view(b, d // window[0], window[0], h // window[1], window[1], w // window[2], window[2], c)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, math.prod(window), c)


def window_reverse(windows: torch.Tensor, window: tuple[int, int, int], b: int, d: int, h: int, w: int) -> torch.Tensor:
    x = windows.view(b, d // window[0], h // window[1], w // window[2], *window, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(b, d, h, w, -1)


class ShiftRegions(NamedTuple):
    grid: tuple[int, int, int]  # windows along (D, H, W)
    masks: torch.Tensor  # [2, 2, 2, N, N] additive mask per window class (last along D, H, W?)


def shift_mask(ids: torch.Tensor) -> torch.Tensor:
    return torch.where(ids[:, None] != ids[None, :], -100.0, 0.0)


@functools.lru_cache(maxsize=64)
def _shift_regions(dp: int, hp: int, wp: int, window: tuple, shift: tuple, device: torch.device) -> ShiftRegions:
    """The masks of the cyclically shifted windows by class: only the last window along an axis mixes regions, so a window's mask
    depends on whether it is the last along D, H and W (8 classes, one [N, N] mask each)."""
    img = torch.zeros(1, dp, hp, wp, 1, device=device, dtype=torch.int16)
    count = 0
    for ds in (slice(-window[0]), slice(-window[0], -shift[0]), slice(-shift[0], None)):
        for hs in (slice(-window[1]), slice(-window[1], -shift[1]), slice(-shift[1], None)):
            for ws in (slice(-window[2]), slice(-window[2], -shift[2]), slice(-shift[2], None)):
                img[:, ds, hs, ws, :] = count
                count += 1
    ids = window_partition(img, window).squeeze(-1).contiguous()
    nd, nh, nw = dp // window[0], hp // window[1], wp // window[2]
    reps = [(ld * (nd - 1) * nh + lh * (nh - 1)) * nw + lw * (nw - 1) for ld in (0, 1) for lh in (0, 1) for lw in (0, 1)]
    masks = torch.stack([shift_mask(ids[r]) for r in reps]).view(2, 2, 2, *ids.shape[1:], ids.shape[1])
    return ShiftRegions((nd, nh, nw), masks)


def _class_slices(count: int) -> tuple[tuple[int, slice], ...]:
    return ((0, slice(0, count - 1)), (1, slice(count - 1, count))) if count > 1 else ((1, slice(0, 1)),)


def relative_position_index(window: tuple[int, int, int]) -> torch.Tensor:
    coords = torch.stack(torch.meshgrid(*(torch.arange(w) for w in window), indexing="ij")).flatten(1)
    rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0)
    rel = rel + torch.tensor([w - 1 for w in window])
    rel[:, :, 0] *= (2 * window[1] - 1) * (2 * window[2] - 1)
    rel[:, :, 1] *= 2 * window[2] - 1
    return rel.sum(-1)


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window: tuple[int, int, int], heads: int, relpos: str = "per_head"):
        super().__init__()
        if relpos not in ("per_head", "v3_shared"):
            raise ValueError(f"relpos {relpos!r}")
        self.heads, self.relpos = heads, relpos
        self.relative_position_bias_table = nn.Parameter(torch.zeros(math.prod(2 * w - 1 for w in window), heads))
        self.register_buffer("relative_position_index", relative_position_index(window), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def bias(self, n: int) -> torch.Tensor:
        index = self.relative_position_index[:n, :n].reshape(-1)
        if self.relpos == "per_head":
            return self.relative_position_bias_table[index].view(n, n, -1).permute(2, 0, 1)
        return self.relative_position_bias_table.flatten()[index].view(1, n, n).expand(self.heads, n, n)

    def forward(self, x: torch.Tensor, regions: ShiftRegions | None) -> torch.Tensor:
        bw, n, c = x.shape
        qkv = self.qkv(x)
        bias = self.bias(n)
        q, k, v = qkv.view(bw, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        if regions is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0).to(q.dtype).contiguous())
            return self.proj(out.transpose(1, 2).reshape(bw, n, c))
        # one SDPA call per window class (at most 8 slices of the window grid, one mask each)
        nd, nh, nw = regions.grid
        grid_shape = (bw // (nd * nh * nw), nd, nh, nw, self.heads, n, c // self.heads)
        q, k, v = (t.reshape(grid_shape) for t in (q, k, v))
        out = q.new_empty(grid_shape)
        for ld, sd in _class_slices(nd):
            for lh, sh in _class_slices(nh):
                for lw, sw in _class_slices(nw):
                    sel = (slice(None), sd, sh, sw)
                    part = q[sel].shape
                    mask = (bias + regions.masks[ld, lh, lw].to(bias.dtype)).to(q.dtype).unsqueeze(0).contiguous()
                    attended = F.scaled_dot_product_attention(*(t[sel].reshape(-1, self.heads, n, c // self.heads) for t in (q, k, v)),
                                                              attn_mask=mask)
                    out[sel] = attended.view(part)
        return self.proj(out.view(bw, self.heads, n, -1).transpose(1, 2).reshape(bw, n, c))


class STL(nn.Module):
    """Swin transformer layer (window attention + MLP), with optional cyclic shift."""

    def __init__(self, dim, heads, window, shift, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.window, self.shift = tuple(window), tuple(shift)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, self.window, heads, relpos=relpos)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), gelu=gelu)

    def _attention(self, x: torch.Tensor, mask: ShiftRegions | None) -> torch.Tensor:
        b, d, h, w, c = x.shape
        window, shift = window_size_for((d, h, w), self.window, self.shift)
        x = self.norm1(x)
        pads = [(window[i] - s % window[i]) % window[i] for i, s in enumerate((d, h, w))]
        x = F.pad(x, (0, 0, 0, pads[2], 0, pads[1], 0, pads[0]))
        _, dp, hp, wp, _ = x.shape
        shifted = any(s > 0 for s in shift)
        if shifted:
            x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
        out = self.attn(window_partition(x, window), mask if shifted else None)
        x = window_reverse(out.view(-1, *window, c), window, b, dp, hp, wp)
        if shifted:
            x = torch.roll(x, shifts=shift, dims=(1, 2, 3))
        return x[:, :d, :h, :w]

    def forward(self, x: torch.Tensor, mask: ShiftRegions | None) -> torch.Tensor:
        x = x + self._attention(x, mask)
        return self.mlp(x, residual=x, norm=self.norm2)


class STG(nn.Module):
    """STLs alternating unshifted and half-window-shifted windows."""

    def __init__(self, dim, depth, heads, window, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.window = tuple(window)
        self.shift = tuple(w // 2 for w in window)
        self.blocks = nn.ModuleList(STL(dim, heads, window, (0, 0, 0) if i % 2 == 0 else self.shift, mlp_ratio, gelu, relpos)
                                    for i in range(depth))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, d, h, w, _ = x.shape
        window, shift = window_size_for((d, h, w), self.window, self.shift)
        padded = tuple(math.ceil(s / window[i]) * window[i] for i, s in enumerate((d, h, w)))
        mask = _shift_regions(*padded, window, shift, x.device) if any(shift) else None
        for block in self.blocks:
            x = block(x, mask)
        return x


class RSTB(nn.Module):
    def __init__(self, dim, depth, heads, window, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.group = STG(dim, depth, heads, window, mlp_ratio, gelu, relpos)
        self.linear = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.linear(self.group(x))


class RSTBWithInputConv(nn.Module):
    """Per-frame 3x3 conv -> LayerNorm -> RSTBs -> LayerNorm; `[B, D, H, W, C_in]` -> `[B, D, H, W, dim]`."""

    def __init__(self, in_channels, dim, num_blocks, depth, heads, window, mlp_ratio=2.0, gelu="tanh", relpos="per_head"):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, dim, 3, padding=1)
        self.norm_in = nn.LayerNorm(dim)
        self.blocks = nn.Sequential(*(RSTB(dim, depth, heads, window, mlp_ratio, gelu, relpos) for _ in range(num_blocks)))
        self.norm_out = nn.LayerNorm(dim)

    def conv_in(self, x: torch.Tensor) -> torch.Tensor:
        b, d, h, w, c = x.shape
        y = self.conv(x.reshape(b * d, h, w, c).permute(0, 3, 1, 2))
        return y.permute(0, 2, 3, 1).reshape(b, d, h, w, -1)

    def body(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_out(self.blocks(self.norm_in(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(self.conv_in(x))


def flow_warp(x: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward warp `x [N, H, W, C]` by `flow [N, H, W, 2]` (x, y): bilinear, zero padding (FP32)."""
    h, w = x.shape[1:3]
    with torch.autocast(x.device.type, enabled=False):
        flow = flow.float()
        ys, xs = torch.meshgrid(torch.arange(h, device=x.device, dtype=flow.dtype), torch.arange(w, device=x.device, dtype=flow.dtype),
                                indexing="ij")
        gx = 2 * (xs + flow[..., 0]) / max(w - 1, 1) - 1
        gy = 2 * (ys + flow[..., 1]) / max(h - 1, 1) - 1
        out = F.grid_sample(x.float().permute(0, 3, 1, 2), torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros",
                            align_corners=True)
    return out.permute(0, 2, 3, 1)


def _deform_attn_full(q, kv, offset, kernel, heads, groups, clip):
    """RVRT's guided deformable attention, all queries at once (the release's `deform_attn_reference`)."""
    n, _, channels, height, width = q.shape
    k_h, k_w = kernel
    taps = k_h * k_w
    dtype, device = q.dtype, q.device
    b = torch.arange(n, device=device)
    frame = (torch.arange(clip, device=device)[None] + b[:, None]) % clip  # query frame b sees its clip's frames (n + b) % clip
    kv_seen = kv[(b // clip)[:, None], frame]  # [N, clip, 2C, H, W]
    ys, xs = torch.meshgrid(torch.arange(height, dtype=dtype, device=device), torch.arange(width, dtype=dtype, device=device), indexing="ij")
    ki, kj = torch.meshgrid(torch.arange(k_h, dtype=dtype, device=device), torch.arange(k_w, dtype=dtype, device=device), indexing="ij")
    base_y = ys + ki.reshape(-1, 1, 1) - k_h // 2
    base_x = xs + kj.reshape(-1, 1, 1) - k_w // 2
    off = offset.view(n, clip, groups, taps, 2, height, width)
    pos_y, pos_x = base_y + off[:, :, :, :, 0], base_x + off[:, :, :, :, 1]
    grid = torch.stack([2 * pos_x / (width - 1) - 1, 2 * pos_y / (height - 1) - 1], dim=-1)
    grid = grid.reshape(n * clip * groups, taps * height, width, 2)
    per_group = 2 * channels // groups
    data = kv_seen.reshape(n * clip * groups, per_group, height, width)
    sampled = F.grid_sample(data, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.view(n, clip, 2, heads, channels // heads, taps, height, width)
    keys, values = sampled[:, :, 0], sampled[:, :, 1]
    dim = channels // heads
    query = q.view(n, 1, heads, dim, 1, height, width) * dim**-0.5
    logits = (query * keys).sum(3)
    attn = logits.transpose(1, 2).reshape(n, heads, clip * taps, height, width).softmax(2)
    attn = attn.view(n, heads, clip, taps, height, width).transpose(1, 2).unsqueeze(3)
    out = (attn * values).sum((1, 4))
    return out.reshape(n, 1, channels, height, width)


def _deform_attn_streamed(q, kv, offset, kernel, heads, groups, clip):
    """The same attention streamed per query frame, clip frame, tap and row strip with an online softmax (bounded memory; the
    release's `_deform_attn_reference_chunked`)."""
    n, _, channels, height, width = q.shape
    k_h, k_w = kernel
    taps = k_h * k_w
    dtype, device = q.dtype, q.device
    dim = channels // heads
    per_group = 2 * channels // groups
    scale = dim**-0.5
    max_strip_pixels = max(width, (64 << 20) // max(2 * channels * q.element_size(), 1))
    row_chunk = max(8, min(height, max_strip_pixels // max(width, 1)))
    ki, kj = torch.meshgrid(torch.arange(k_h, dtype=dtype, device=device), torch.arange(k_w, dtype=dtype, device=device), indexing="ij")
    tap_dy = (ki.reshape(-1) - k_h // 2).tolist()
    tap_dx = (kj.reshape(-1) - k_w // 2).tolist()
    xs = torch.arange(width, dtype=dtype, device=device)
    inv_w, inv_h = 2.0 / max(width - 1, 1), 2.0 / max(height - 1, 1)
    off = offset.view(n, clip, groups, taps, 2, height, width)
    out = q.new_empty((n, 1, channels, height, width))
    for b_idx in range(n):
        batch_id = b_idx // clip
        q_b = q[b_idx, 0].view(heads, dim, height, width)
        for y0 in range(0, height, row_chunk):
            y1 = min(height, y0 + row_chunk)
            rows = y1 - y0
            ys = torch.arange(y0, y1, dtype=dtype, device=device)
            q_strip = q_b[:, :, y0:y1, :] * scale
            m = torch.full((heads, rows, width), float("-inf"), dtype=dtype, device=device)
            denom = torch.zeros((heads, rows, width), dtype=dtype, device=device)
            acc = torch.zeros((heads, dim, rows, width), dtype=dtype, device=device)
            for c_idx in range(clip):
                data = kv[batch_id, (c_idx + b_idx) % clip].reshape(groups, per_group, height, width)
                off_bc = off[b_idx, c_idx]
                for t_idx in range(taps):
                    pos_y = ys[:, None] + (tap_dy[t_idx] + off_bc[:, t_idx, 0, y0:y1, :])
                    pos_x = xs[None, :] + (tap_dx[t_idx] + off_bc[:, t_idx, 1, y0:y1, :])
                    grid = torch.stack((pos_x * inv_w - 1.0, pos_y * inv_h - 1.0), dim=-1)
                    sampled = F.grid_sample(data, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
                    keys, vals = sampled.view(2, heads, dim, rows, width).unbind(0)
                    logit = (q_strip * keys).sum(1)
                    new_m = torch.maximum(m, logit)
                    alpha, beta = torch.exp(m - new_m), torch.exp(logit - new_m)
                    denom = denom * alpha + beta
                    acc = acc * alpha.unsqueeze(1) + vals * beta.unsqueeze(1)
                    m = new_m
            out[b_idx, 0, :, y0:y1, :] = (acc / denom.unsqueeze(1)).reshape(channels, rows, width)
    return out


def deform_attn(q, kv, offset, kernel=(3, 3), heads=12, groups=12, clip=2):
    """Guided deformable attention in FP32. `q [B·clip, 1, C, H, W]` (projected queries), `kv [B, clip, 2C, H, W]` (keys and values),
    `offset [B·clip, clip·G·K·2, H, W]` (dy, dx) in LR px. Query frame b sees its clip's frames in the order (n + b) % clip; the first
    G/2 groups sample the keys and the last G/2 the values; each head attends over clip·K bilinear samples (zero padding)."""
    n, one, channels, height, width = q.shape
    if one != 1 or n % clip or kv.shape != (n // clip, clip, 2 * channels, height, width):
        raise ValueError(f"expected q [B·clip, 1, C, H, W] and kv [B, clip, 2C, H, W]; got {tuple(q.shape)}, {tuple(kv.shape)}")
    if offset.shape != (n, clip * groups * kernel[0] * kernel[1] * 2, height, width):
        raise ValueError(f"offset shape {tuple(offset.shape)} does not match clip {clip}, groups {groups}, kernel {kernel}")
    with torch.autocast(q.device.type, enabled=False):
        q, kv, offset = (t.float().contiguous() for t in (q, kv, offset))
        if not torch.is_grad_enabled() and n * height * width > CHUNK_PIXELS:
            return _deform_attn_streamed(q, kv, offset, kernel, heads, groups, clip)
        return _deform_attn_full(q, kv, offset, kernel, heads, groups, clip)


class GuidedDeformAttn(nn.Module):
    """RVRT's guided deformable attention: flow-guided offsets + deformable attention over the clip."""

    def __init__(self, cfg: RVRTConfig):
        super().__init__()
        dim, clip = cfg.dim, cfg.clip
        taps = cfg.gda_window[0] * cfg.gda_window[1]
        self.cfg = cfg
        layers: list[nn.Module] = [nn.Conv2d(dim * (1 + clip) + clip * 2, 64, 1), nn.LeakyReLU(0.1)]
        for _ in range(4):
            layers += [nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(0.1)]
        layers.append(nn.Conv2d(64, clip * cfg.gda_groups * taps * 2, 1))
        self.conv_offset = nn.Sequential(*layers)
        self.proj_q = nn.Linear(dim, 2 * dim)
        self.proj_k = nn.Linear(dim, 2 * dim)
        self.proj_v = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(2 * dim, dim)
        self.mlp = Mlp(dim, 2 * dim, dim, gelu=cfg.gelu)
        if cfg.align not in ("warp", "iart"):
            raise ValueError(f"align must be 'warp' or 'iart', got {cfg.align!r}")
        self.implicit = ImplicitWarp(dim, cfg.iart_heads) if cfg.align == "iart" else None

    def align(self, feat: torch.Tensor, target: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """`feat [n, clip, h, w, C]` aligned frame by frame to `target` along `flow`."""
        if self.implicit is None:
            return flow_warp(feat.flatten(0, 1), flow.flatten(0, 1)).view_as(feat).to(feat.dtype)
        out = self.implicit(feat.flatten(0, 1), target.flatten(0, 1), flow.flatten(0, 1))
        return out.view(*feat.shape[:-1], out.shape[-1])

    def forward(self, q, k, v, flows: list[torch.Tensor], return_flows: bool):
        """`q, k, v [n, clip, h, w, C]`; `flows` 2 x `[n, clip, h, w, 2]`."""
        n, clip, h, w, _ = q.shape
        first, second = self.align(v, q, flows[0]), self.align(v.flip(1), q, flows[1])
        x = torch.cat([q, first, second, flows[0].to(q.dtype), flows[1].to(q.dtype)], dim=-1).reshape(n * clip, h, w, -1)
        del first, second
        offset = self.conv_offset(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).reshape(n, clip, h, w, -1)
        with torch.autocast(q.device.type, enabled=False):  # offsets are sampling positions: FP32
            offset1, offset2 = (self.cfg.max_residue * torch.tanh(offset.float())).chunk(2, -1)
            repeats = offset1.shape[-1] // 2
            offset1 = offset1 + flows[0].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset2 = offset2 + flows[1].float().flip(-1).repeat(1, 1, 1, 1, repeats)
            offset = torch.cat([offset1, offset2], -1).reshape(n * clip, h, w, -1).permute(0, 3, 1, 2)
        channels = 2 * self.cfg.dim
        query = self.proj_q(q).reshape(n * clip, h, w, channels).permute(0, 3, 1, 2).unsqueeze(1)
        kv = torch.cat([self.proj_k(k), self.proj_v(v)], -1).permute(0, 1, 4, 2, 3)
        out = deform_attn(query, kv, offset, self.cfg.gda_window, self.cfg.gda_heads, self.cfg.gda_groups, clip)
        out = self.proj(out.squeeze(1).permute(0, 2, 3, 1).reshape(n, clip, h, w, channels))
        out = self.mlp(out, residual=out)
        if not return_flows:
            return out
        mean = [o.reshape(n, clip, h, w, -1, 2).mean(-2).flip(-1) for o in (offset1, offset2)]
        return out, mean[0], mean[1]


class RVRT(nn.Module):
    """The RVRT feature encoder on channels-last tensors."""

    def __init__(self, cfg: RVRTConfig = RVRT128_IART):
        super().__init__()
        self.cfg = cfg
        dim, win = cfg.dim, cfg.window
        stage = {"depth": cfg.depths[0], "heads": cfg.heads, "mlp_ratio": cfg.mlp_ratio, "gelu": cfg.gelu, "relpos": cfg.relpos}
        self.feat_extract = RSTBWithInputConv(3, dim, cfg.num_blocks[0], window=(1, win[1], win[2]), **stage)
        self.deform_align = nn.ModuleDict({m: GuidedDeformAttn(cfg) for m in MODULES})
        stage["depth"] = cfg.depths[1]
        self.backbone = nn.ModuleDict({m: RSTBWithInputConv((2 + i) * dim, dim, cfg.num_blocks[1], window=win, **stage)
                                       for i, m in enumerate(MODULES)})
        stage["depth"] = cfg.depths[2]
        self.reconstruction = RSTBWithInputConv(5 * dim, dim, cfg.num_blocks[2], window=(1, win[1], win[2]), **stage)
        self.conv_before_upsampler = nn.Conv2d(dim, cfg.out_channels, 1)

    def shallow_features(self, lqs: torch.Tensor, extra: torch.Tensor | None = None) -> torch.Tensor:
        """`[B, T, H, W, dim]`: a function of each frame alone (per-frame convolution, windows of one frame), computed a clip at a time."""
        step = self.cfg.clip
        out = []
        for start in range(0, lqs.shape[1], step):
            x = self.feat_extract.conv_in(lqs[:, start:start + step])
            if extra is not None:
                x = x + extra[:, start:start + step]
            out.append(self.feat_extract.body(x))
        return torch.cat(out, 1)

    def propagate(self, feats: dict, flows: torch.Tensor, name: str, updated: dict) -> None:
        """One propagation branch over the clips, in traversal order; the branch's features are stored in chronological order."""
        clip = self.cfg.clip
        t = flows.shape[1]
        backward = name.startswith("backward")
        flow_idx = list(range(t + 1))[::-1] if backward else list(range(-1, t))
        clip_idx = list(range((t + 1) // clip))
        if backward:
            clip_idx = clip_idx[::-1]
        first_round = name.endswith("_1")
        if first_round:
            updated[f"{name}_n1"], updated[f"{name}_n2"] = [], []

        def frames(x):
            return x.flip(1) if backward else x

        keys = [k for k in feats if k != name]
        last = keys[-1]
        backbone = self.backbone[name]
        feat_prop = None
        for i, idx in enumerate(clip_idx):
            if i > 0:
                if first_round:
                    f01, f12, f23 = (flows[:, flow_idx[clip * i + j]] for j in (-1, 0, 1))
                    f02 = f12 + flow_warp(f01, f12)
                    f13 = f23 + flow_warp(f12, f23)
                    f03 = f23 + flow_warp(f02, f23)
                    flow_n1, flow_n2 = torch.stack([f02, f13], 1), torch.stack([f12, f03], 1)
                else:
                    first = name.replace("_2", "_1")
                    flow_n1, flow_n2 = updated[f"{first}_n1"][i - 1], updated[f"{first}_n2"][i - 1]
                feat_q = frames(feats[last][idx])
                feat_k = frames(feats[last][clip_idx[i - 1]])
                align = self.deform_align[name]
                if first_round:
                    feat_prop, flow_n1, flow_n2 = align(feat_q, feat_k, feat_prop, [flow_n1, flow_n2], True)
                    updated[f"{name}_n1"].append(flow_n1)
                    updated[f"{name}_n2"].append(flow_n2)
                else:
                    feat_prop = align(feat_q, feat_k, feat_prop, [flow_n1, flow_n2], False)
            prop = torch.zeros_like(feats[last][idx]) if feat_prop is None else feat_prop
            inputs = [frames(feats[k][idx]) for k in keys] + [prop]
            feat_prop = prop + backbone(torch.cat(inputs, -1))
            feats[name].append(feat_prop)
        if backward:
            feats[name] = [f.flip(1) for f in feats[name][::-1]]

    def forward(self, lqs: torch.Tensor, flows_backward: torch.Tensor, flows_forward: torch.Tensor,
                extra: torch.Tensor | None = None) -> torch.Tensor:
        """`lqs [B, T, H, W, 3]` (standardised), flows `[B, T-1, H, W, 2]`: `flows_backward[:, i]` frame i -> i+1 (on i),
        `flows_forward[:, i]` frame i+1 -> i (on i+1). `extra [B, T, H, W, dim]` is added after the shallow input conv.
        Returns `[B, T, H, W, out_channels]`."""
        b, t, h, w = lqs.shape[:4]
        if t % self.cfg.clip:
            raise ValueError(f"T = {t} must be a multiple of the clip size {self.cfg.clip}")
        shallow = self.shallow_features(lqs, extra)
        feats = {"shallow": list(shallow.split(self.cfg.clip, dim=1))}
        del shallow
        updated: dict = {}
        for name in MODULES:
            feats[name] = []
            self.propagate(feats, flows_backward if name.startswith("backward") else flows_forward, name, updated)
        del updated
        # the reconstruction is per frame (temporal window 1): a clip at a time, never all five branches of the window at once
        out = []
        conv = self.conv_before_upsampler
        for i in range(t // self.cfg.clip):
            hr = self.reconstruction(torch.cat([v[i] for v in feats.values()], -1))
            n = hr.shape[1]
            y = F.leaky_relu(conv(hr.reshape(b * n, h, w, -1).permute(0, 3, 1, 2)), 0.1)
            out.append(y.permute(0, 2, 3, 1).reshape(b, n, h, w, -1))
        return torch.cat(out, 1)


class RVRTEncoder(nn.Module):
    """Frames `[B, T, 3, H, W]` in [0, 1] + `ClipFlows` -> features `[B, T, C, H, W]`. Input standardised with ImageNet statistics; an odd
    T is padded by repeating the last frame (zero flow to it) and cropped back."""

    def __init__(self, cfg: RVRTConfig = RVRT128_IART, cond_channels: int = 0):
        super().__init__()
        self.rvrt = RVRT(cfg)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD), persistent=False)
        self.cond_in = nn.Conv2d(cond_channels, cfg.dim, 3, padding=1) if cond_channels else None

    def forward(self, frames: torch.Tensor, flows: ClipFlows, cond: torch.Tensor | None = None) -> torch.Tensor:
        b, t = frames.shape[:2]
        flows_backward, flows_forward = (f.permute(0, 1, 3, 4, 2) for f in (flows.fwd, flows.bwd))
        lqs = (frames.permute(0, 1, 3, 4, 2) - self.mean) / self.std
        extra = None
        if self.cond_in is not None:
            if cond is None:
                raise ValueError("this encoder takes conditioning maps")
            extra = self.cond_in(cond.flatten(0, 1).to(frames.dtype)).unflatten(0, (b, t)).permute(0, 1, 3, 4, 2)
        pad = -t % self.rvrt.cfg.clip
        if pad:
            zeros = flows_backward.new_zeros(b, pad, *flows_backward.shape[2:])
            flows_backward, flows_forward = torch.cat([flows_backward, zeros], 1), torch.cat([flows_forward, zeros], 1)
            lqs = torch.cat([lqs, lqs[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
            if extra is not None:
                extra = torch.cat([extra, extra[:, -1:].expand(-1, pad, -1, -1, -1)], 1)
        out = self.rvrt(lqs, flows_backward, flows_forward, extra=extra)[:, :t]
        return out.permute(0, 1, 4, 2, 3)


def encoder_config(out_channels: int) -> RVRTConfig:
    return replace(RVRT128_IART, out_channels=out_channels)
