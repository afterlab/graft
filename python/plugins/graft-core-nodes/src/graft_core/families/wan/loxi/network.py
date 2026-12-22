"""The Loxi-Edit DiT (Soul-AILab/Loxi-Edit `wan/modules/model_loxiedit.py`, Apache-2.0): the Wan 2.1 network of
`families/wan/network.py` with a self-attention that reads and writes the per-step key/value cache (`cache.py`) and takes its
rotary angles for the queries and the keys apart, as the release does. The weights have the plain Wan 2.1 T2V 1.3B names and
shapes; nothing else is in the files.

What the release does, kept: the cached keys are the normalised, unrotated keys in the compute dtype, rotated again with the
whole window's angles on every call; the queries are rotated in float32 and rounded once. What is not ported: SLA (sparse
attention), SageAttention, the Triton rotary kernel, the fp8 / mxfp8 GEMMs and torch.compile (speed only); attention is the
shared call site.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan import config as C
from graft_core.families.wan.network import SelfAttention, WanBlock, WanConfig, WanModel, _dtype_for, _layer_norm, _lin, _lin32, apply_rope, \
    sinusoidal, unpatchify

CACHE_FRAMES = 8  # latent frames of tokens a step's cache holds: the reference, the history and the chunk's noise and driving latent
ROPE_FRAMES = 6  # rotary positions in time: the window of the release stops at 6


@dataclass
class Freqs:
    """cos / sin of the queries and of the keys (`[N, head_dim / 2]` each)."""

    q: tuple[torch.Tensor, torch.Tensor]
    k: tuple[torch.Tensor, torch.Tensor]


class LoxiSelfAttention(SelfAttention):
    def forward(self, x: torch.Tensor, freqs: Freqs, cache, dtype: torch.dtype) -> torch.Tensor:  # type: ignore[override]
        q = self.norm_q(_lin(self.q, x, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        k = self.norm_k(_lin(self.k, x, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        v = _lin(self.v, x, dtype).to(dtype).unflatten(-1, (self.heads, -1))
        keys, values = cache.update(k, v)
        out = attention(apply_rope(q, freqs.q, dtype), apply_rope(keys, freqs.k, dtype), values, layout="bshd").flatten(2)
        return _lin(self.o, out, dtype)


class LoxiBlock(WanBlock):
    def __init__(self, cfg: WanConfig):
        super().__init__(cfg)
        self.self_attn = LoxiSelfAttention(cfg.dim, cfg.num_heads, cfg.eps)

    def forward(self, x: torch.Tensor, e0: torch.Tensor, context: torch.Tensor, freqs: Freqs, cache,  # type: ignore[override]
                dtype: torch.dtype) -> torch.Tensor:
        e = list((self.modulation.float() + e0).chunk(6, dim=1))
        y = self.self_attn((_layer_norm(x, self.eps) * (1 + e[1]) + e[0]).to(dtype), freqs, cache, dtype)
        x = x + y.float() * e[2]
        cross_in = _layer_norm(x, self.eps, self.norm3) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(cross_in.to(dtype), context, 0, dtype).float()
        h = self.ffn[1](_lin(self.ffn[0], (_layer_norm(x, self.eps) * (1 + e[4]) + e[3]).to(dtype), dtype))
        return x + _lin(self.ffn[2], h, dtype).float() * e[5]


class LoxiModel(WanModel):
    """`forward(x, t, context, freqs, caches)`: `x [1, 16, T, h, w]` the frames of one call (the reference latent, the noisy latent and
    the driving latent, in that order in time), `t` the timestep in [0, 1000], `context [1, L, text_dim]` (zero-padded to 512 here),
    `freqs` the call's rotary angles, `caches` one cache view per block (`cache.StepCache.layer`); returns the flow prediction
    `[1, 16, T, H, W]` float32."""

    block_type = LoxiBlock

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, freqs: Freqs = None, caches=None,  # type: ignore[override]
                **_unused) -> torch.Tensor:
        cfg, dt = self.config, self.compute_dtype
        pe = self.patch_embedding
        tokens = pe(x.to(_dtype_for(pe, dt)))
        grid = tuple(int(n) for n in tokens.shape[2:])
        tokens = tokens.flatten(2).transpose(1, 2).float()
        t = torch.as_tensor(t, device=tokens.device).float().reshape(-1)
        e = _lin32(self.time_embedding[2], F.silu(_lin32(self.time_embedding[0], sinusoidal(cfg.freq_dim, t), dt)), dt)
        e0 = _lin32(self.time_projection[1], F.silu(e), dt).unflatten(1, (6, cfg.dim))
        if context.shape[1] < C.TEXT_LEN:
            context = F.pad(context, (0, 0, 0, C.TEXT_LEN - context.shape[1]))
        ctx = _lin(self.text_embedding[2], self.text_embedding[1](_lin(self.text_embedding[0], context, dt)).to(dt), dt).to(dt)
        for block, cache in zip(self.blocks, caches):
            tokens = block(tokens, e0, ctx, freqs, cache, dt)
        return unpatchify(self.head(tokens, e, dt), grid, cfg.patch, cfg.out_dim)


# -- rotary angles ---------------------------------------------------------------------------------------------------

def _inv(size: int, device: torch.device, theta: float = 10000.0) -> torch.Tensor:
    return 1.0 / torch.pow(theta, torch.arange(0, size, 2, device=device, dtype=torch.float64) / size)


def angles(head_dim: int, rows: int, cols: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The release's three angle tables (float64, `[N, head_dim / 2]`): the video's `[ROPE_FRAMES * rows * cols]` (time, height and
    width parts of `rope_params`), the driving latent's (the same plus the visual id 1 of `rope_params(1024, head_dim)`) and the
    reference picture's (time 0 plus the visual id 2)."""
    parts = (head_dim - 4 * (head_dim // 6), 2 * (head_dim // 6), 2 * (head_dim // 6))
    f, h, w = ROPE_FRAMES, rows, cols
    cols_ = []
    for size, n, view in zip(parts, (f, h, w), ((f, 1, 1), (1, h, 1), (1, 1, w))):
        a = torch.outer(torch.arange(n, device=device, dtype=torch.float64), _inv(size, device))
        cols_.append(a.view(*view, -1).expand(f, h, w, -1))
    video = torch.cat(cols_, dim=-1).reshape(f * h * w, head_dim // 2)
    visual = _inv(head_dim, device)
    return video, video + visual, video[: h * w] + 2 * visual


def cos_sin(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(a).float(), torch.sin(a).float()


def call_freqs(tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor], start: int, frames: int, frame_len: int) -> Freqs:
    """The angles of one call (eval_loxi_edit.py): the first chunk (`start` 0) rotates its own reference, noise and driving
    tokens alike; later chunks rotate their queries at position `min(start, 5)` and the keys of the whole cache (reference, history,
    this chunk's driving latent), and stay at position 5 from then on."""
    video, driving, reference = tables
    if start == 0:
        k = torch.cat([reference, video[: frames * frame_len], driving[: frames * frame_len]])
        both = cos_sin(k)
        return Freqs(both, both)
    r = min(start, ROPE_FRAMES - 1)
    span = slice(r * frame_len, (r + frames) * frame_len)
    q = torch.cat([video[span], driving[span]])
    k = torch.cat([reference, video[: (r + frames) * frame_len], driving[span]])
    return Freqs(cos_sin(q), cos_sin(k))


def frame_len(height: int, width: int) -> int:
    """Tokens of one latent frame at a picture of `height` x `width` px (VAE x8, patch 2 x 2)."""
    return (height // 16) * (width // 16)

