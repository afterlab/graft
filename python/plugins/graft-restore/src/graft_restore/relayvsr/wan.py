"""The RelayVSR reference model: Wan 2.2 TI2V-5B adapted for streaming super-resolution.

Ported from kopperx/RelayVSR `refvsr_inference/models/wan/{transformer,lq_proj,sampling}.py` (Apache-2.0, itself from
diffusers' WanTransformer3DModel; the original Wan names are used, as in the repackaged files). One call denoises one
reference latent frame in one flow step at t = 1000 (`x0 = noise - v`). Per call:

- the patch tokens of the noise latent plus the low-quality projection of the input frame (pixel-unshuffled, 1x1 conv,
  RMSNorm, SiLU, 3x3 stride-2 conv, RMSNorm, SiLU, linear);
- 30 Wan blocks; self-attention over the current frame and up to `context - 1` earlier reference frames from a ring cache
  of normalised, unrotated keys and values, rotated on use with temporal positions relative to
  `max(0, frame - training_frames + 1)`, inside a local spatial window (`local.py`, clamp rule); cross-attention to the
  prompt embedding stored in the file (its keys and values computed once per stream);
- the Wan head; the timestep embedding is the same for every token and every frame, so it is computed once.

Norms and modulation compute in float32 and round to the compute dtype after every sublayer, as the release does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from graft_restore.relayvsr.config import WanConfig
from graft_restore.relayvsr.local import local_attention


class RMSNorm2d(nn.Module):
    """RMSNorm over the channels of `[B, C, H, W]`, in float32."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=1, keepdim=True) + self.eps)
        return (y * self.weight.float()[:, None, None]).to(x.dtype)


class LQProj(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.conv1 = nn.Conv2d(cfg.lq_in, cfg.lq_hidden1, kernel_size=1)
        self.norm1 = RMSNorm2d(cfg.lq_hidden1)
        self.conv2 = nn.Conv2d(cfg.lq_hidden1, cfg.lq_hidden2, kernel_size=3, stride=2, padding=1)
        self.norm2 = RMSNorm2d(cfg.lq_hidden2)
        self.linear = nn.Linear(cfg.lq_hidden2, cfg.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`[1, lq_in, H, W]` (pixel-unshuffled frame) -> `[1, H/2 * W/2, dim]`."""
        x = F.silu(self.norm1(self.conv1(x)))
        x = F.silu(self.norm2(self.conv2(x)))
        return self.linear(x.flatten(2).transpose(1, 2))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.norm_q = nn.RMSNorm(dim, eps=eps)
        self.norm_k = nn.RMSNorm(dim, eps=eps)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        return x.unflatten(-1, (self.heads, -1))  # [1, N, heads, head_dim]


class Block(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.dim, self.eps = cfg.dim, cfg.eps
        self.self_attn = Attention(cfg.dim, cfg.heads, cfg.eps)
        self.cross_attn = Attention(cfg.dim, cfg.heads, cfg.eps)
        self.norm3 = nn.LayerNorm(cfg.dim, eps=cfg.eps, elementwise_affine=True)  # the cross-attention input norm
        self.ffn = nn.Sequential(nn.Linear(cfg.dim, cfg.ffn), nn.GELU(approximate="tanh"), nn.Linear(cfg.ffn, cfg.dim))
        self.modulation = nn.Parameter(torch.zeros(1, 6, cfg.dim))

    def _ln(self, x: torch.Tensor, affine: bool = False) -> torch.Tensor:
        if affine:
            return F.layer_norm(x.float(), (self.dim,), self.norm3.weight.float(), self.norm3.bias.float(), self.eps)
        return F.layer_norm(x.float(), (self.dim,), eps=self.eps)

    def cross_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.cross_attn
        k = a.split(a.norm_k(a.k(context))).transpose(1, 2)
        v = a.split(a.v(context)).transpose(1, 2)
        return k, v

    def forward(self, x: torch.Tensor, e: torch.Tensor, stream: Stream, index: int, rope: tuple, grid: tuple[int, int]) -> torch.Tensor:
        from graft_core.components.attention import attention

        shift, scale, gate, c_shift, c_scale, c_gate = (self.modulation.float() + e.float()).unbind(1)  # each [1, dim]
        a = self.self_attn
        n = (self._ln(x) * (1 + scale) + shift).to(x.dtype)
        q = a.split(a.norm_q(a.q(n)))
        k = a.split(a.norm_k(a.k(n)))
        v = a.split(a.v(n))
        keys, values = stream.store(index, k, v)
        q_rope, k_rope = rope
        q = apply_rope(q, q_rope).transpose(1, 2)
        keys = apply_rope(keys, k_rope).transpose(1, 2)
        values = values.transpose(1, 2)
        h, w = grid
        frames = keys.shape[2] // (h * w)
        out = local_attention(q, keys, values, h=h, w=w, windows=(stream.window,) * frames, mode="clamp")
        x = (x.float() + a.o(out.transpose(1, 2).flatten(2)) * gate).to(x.dtype)
        c = self.cross_attn
        n = self._ln(x, affine=True).to(x.dtype)
        q = c.split(c.norm_q(c.q(n))).transpose(1, 2)
        if stream.cross[index] is None:  # once per stream, here: a streamed block has its weights only during its own call
            stream.cross[index] = self.cross_kv(stream.context_tokens)
        ck, cv = stream.cross[index]
        x = x + c.o(attention(q, ck, cv).transpose(1, 2).flatten(2))
        n = (self._ln(x) * (1 + c_scale) + c_shift).to(x.dtype)
        return (x.float() + self.ffn(n).float() * c_gate).to(x.dtype)


class Head(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.head = nn.Linear(cfg.dim, cfg.out_channels * math.prod(cfg.patch))
        self.modulation = nn.Parameter(torch.zeros(1, 2, cfg.dim))


# -------------------------------------------------------------------------------------------------------------------- rope


def _axis_freqs(dim: int, theta: float = 10000.0) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64)[: dim // 2] / dim))


def rope_table(cfg: WanConfig, frames: tuple[int, ...], h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[len(frames) * h * w, head_dim / 2]` (one angle per channel pair) for temporal positions `frames` and
    the `h x w` grid; the head's channels are split 44 / 42 / 42 (t, h, w) as diffusers' WanRotaryPosEmbed."""
    hd = cfg.head_dim
    hw_dim = 2 * (hd // 6)
    t_dim = hd - 2 * hw_dim
    parts = []
    for pos, dim, shape in ((torch.tensor(frames, dtype=torch.float64), t_dim, (len(frames), 1, 1)),
                            (torch.arange(h, dtype=torch.float64), hw_dim, (1, h, 1)), (torch.arange(w, dtype=torch.float64), hw_dim, (1, 1, w))):
        ang = torch.outer(pos, _axis_freqs(dim))
        parts.append(ang.view(*shape, -1).expand(len(frames), h, w, -1))
    ang = torch.cat(parts, dim=-1).reshape(len(frames) * h * w, -1)
    return ang.cos().float().to(device), ang.sin().float().to(device)


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Rotate adjacent channel pairs of `x` `[1, N, heads, D]` (tables `[N, D/2]`) in float32."""
    cos, sin = (t[None, :, None, :] for t in rope)
    x1, x2 = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2).to(x.dtype)


# ------------------------------------------------------------------------------------------------------------------ stream


@dataclass
class Stream:
    """The state of one video: the fixed conditioning and the reference frames' keys and values."""

    e: torch.Tensor  # [1, 6, dim] block modulation from the timestep
    temb: torch.Tensor  # [1, dim]
    context_tokens: torch.Tensor  # [1, L, dim] the projected prompt
    cross: list[tuple[torch.Tensor, torch.Tensor] | None]  # per block the prompt's keys and values
    context: int
    window: tuple[int, int]
    frame: int = 0
    tokens: int = 0
    keys: list[torch.Tensor | None] = field(default_factory=list)
    values: list[torch.Tensor | None] = field(default_factory=list)

    def store(self, index: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write this frame's keys / values into the ring slot `frame % context`; the valid slots, in slot order."""
        if not self.keys:
            self.keys = [None] * len(self.cross)
            self.values = [None] * len(self.cross)
        if self.keys[index] is None:
            self.tokens = k.shape[1]
            self.keys[index] = k.new_empty(1, self.context * self.tokens, *k.shape[2:])
            self.values[index] = v.new_empty(1, self.context * self.tokens, *v.shape[2:])
        slot = self.frame % self.context
        n = self.tokens
        self.keys[index][:, slot * n:(slot + 1) * n] = k
        self.values[index][:, slot * n:(slot + 1) * n] = v
        valid = min(self.frame + 1, self.context) * n
        return self.keys[index][:, :valid], self.values[index][:, :valid]


class RelayWan(nn.Module):
    def __init__(self, cfg: WanConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embedding = nn.Conv3d(cfg.in_channels, cfg.dim, kernel_size=cfg.patch, stride=cfg.patch)
        self.text_embedding = nn.Sequential(nn.Linear(cfg.text_dim, cfg.dim), nn.GELU(approximate="tanh"), nn.Linear(cfg.dim, cfg.dim))
        self.time_embedding = nn.Sequential(nn.Linear(cfg.freq_dim, cfg.dim), nn.SiLU(), nn.Linear(cfg.dim, cfg.dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(cfg.dim, 6 * cfg.dim))
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.head = Head(cfg)
        self.lq_proj_in = LQProj(cfg)

    def _dtype(self) -> torch.dtype:
        return self.head.modulation.dtype

    @torch.no_grad()
    def begin(self, prompt: torch.Tensor, timestep: float = 1000.0) -> Stream:
        """A new stream conditioned on `prompt` `[L, text_dim]` at the release's one-step timestep."""
        cfg, dt = self.cfg, self._dtype()
        device = self.head.modulation.device
        half = cfg.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=device) / half)
        ang = timestep * freqs
        t = torch.cat([ang.cos(), ang.sin()])[None]  # diffusers Timesteps(flip_sin_to_cos=True, shift 0)
        temb = self.time_embedding(t.to(dt)).to(dt)
        e = self.time_projection(temb).unflatten(1, (6, cfg.dim))
        context = self.text_embedding(prompt.to(device=device, dtype=dt)[None])
        return Stream(e=e, temb=temb, context_tokens=context, cross=[None] * len(self.blocks), context=cfg.context, window=tuple(cfg.window))

    def lq_input(self, lr: torch.Tensor) -> torch.Tensor:
        """The low-quality projection's input from a padded frame `[1, 3, H, W]` in -1..1: x4 bilinear-upsamples it 4x and
        pixel-unshuffles by 16, x2 pixel-unshuffles the frame by 8 (both land on the token grid H / stride)."""
        if self.cfg.scale == 4:
            lr = F.interpolate(lr, scale_factor=4, mode="bilinear", align_corners=False)
        return F.pixel_unshuffle(lr, self.cfg.lq_patch)

    @torch.no_grad()
    def step(self, stream: Stream, latent: torch.Tensor, lr: torch.Tensor) -> torch.Tensor:
        """One reference frame: noise latent `[1, C, 1, h, w]` and the padded frame `[1, 3, H, W]` -> velocity like `latent`."""
        cfg, dt = self.cfg, self._dtype()
        pt, ph, pw = cfg.patch
        _, _, f, lh, lw = latent.shape
        gh, gw = lh // ph, lw // pw
        x = self.patch_embedding(latent.to(dt)).flatten(2).transpose(1, 2)
        x = x + self.lq_proj_in(self.lq_input(lr.to(dt)))
        frame, window = stream.frame, stream.context
        valid = min(frame + 1, window)
        origin = max(0, frame - cfg.training_frames + 1)
        slots = tuple(frame - ((frame - s) % window) - origin for s in range(valid))
        q_rope = rope_table(cfg, (frame - origin,), gh, gw, x.device)
        k_rope = rope_table(cfg, slots, gh, gw, x.device)
        for i, block in enumerate(self.blocks):
            x = block(x, stream.e, stream, i, (q_rope, k_rope), (gh, gw))
        stream.frame += 1
        shift, scale = (self.head.modulation + stream.temb[:, None]).unbind(1)
        x = (F.layer_norm(x.float(), (cfg.dim,), eps=cfg.eps) * (1 + scale) + shift).to(dt)
        x = self.head.head(x)
        x = x.view(1, f // pt, gh, gw, pt, ph, pw, -1).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return x.reshape(1, -1, f, lh, lw)
