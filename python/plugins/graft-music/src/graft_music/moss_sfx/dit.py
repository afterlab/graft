"""The MOSS-SoundEffect v2.0 audio DiT: a Wan-shaped transformer over the 128-channel DAC latents of a clip (one token per
latent frame), flow matching, adaLN-zero blocks with a self attention that carries rotary positions, a cross attention to the
text tokens and a tanh-GELU feed forward. Tensor names are the release's diffusers names (`blocks.N.attn1.to_q`,
`condition_embedder.*`, `proj_out`), so the file loads without renaming; the shapes give the configuration.

Re-expressed from OpenMOSS/MOSS-TTS `moss_soundeffect_v2` (Apache-2.0, SOURCE.md): `WanAudioModel`, `DiTBlock` and `model_fn_wan_video`.
Precision follows the release (its pipeline runs under bf16 autocast, the time embedding and the modulations in float32): the
weights are held in the loader's dtype, the residual stream and every norm, modulation and rotary product run in float32, and a
linear layer takes its input in the dtype of its weights.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_core.toolkit.attention import attention

HEAD_DIM = 128  # every release size: dim / heads
EPS = 1e-6
MAX_FRAMES = 16384  # rotary table length of the release
THETA = 10000.0
MARKER = "condition_embedder.time_proj.weight"


def sinusoidal(dim: int, t: torch.Tensor) -> torch.Tensor:
    """`[B, dim]` float32: cos then sin of t * 10000^(-i / (dim / 2)), computed in float64 as the release does."""
    half = torch.arange(dim // 2, dtype=torch.float64, device=t.device).div(dim // 2)
    s = torch.outer(t.to(torch.float64), torch.pow(10000.0, -half))
    return torch.cat([torch.cos(s), torch.sin(s)], dim=1).to(torch.float32)


def rotary(frames: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin `[frames, 1, HEAD_DIM / 2]` of the one-dimensional rotary table (positions 0..frames - 1, theta 10000)."""
    inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64)[: HEAD_DIM // 2] / HEAD_DIM))
    ang = torch.outer(torch.arange(frames, dtype=torch.float64), inv).to(device)
    return ang.cos().float().unsqueeze(1), ang.sin().float().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`x` `[B, S, H, D]`, neighbouring pairs (2i, 2i + 1) rotated; computed in float32."""
    x = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = x[..., 0], x[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def linear(m: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return m(x.to(m.weight.dtype))


def linear32(m: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """A linear layer in float32 whatever the weights are held in (the time path of the release runs in float32)."""
    return F.linear(x.float(), m.weight.float(), None if m.bias is None else m.bias.float())


def layer_norm(x: torch.Tensor, norm: nn.LayerNorm | None = None) -> torch.Tensor:
    if norm is None:
        return F.layer_norm(x.float(), x.shape[-1:], None, None, EPS)
    return F.layer_norm(x.float(), norm.normalized_shape, norm.weight.float(), norm.bias.float(), EPS)


class RMSNorm(nn.Module):
    """x / rms(x) * weight over the whole width, in float32 (torch.nn.RMSNorm with eps 1e-6 under the release's autocast)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * self.weight.float()


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.to_q, self.to_k, self.to_v = (nn.Linear(dim, dim) for _ in range(3))
        self.to_out = nn.ModuleList([nn.Linear(dim, dim)])
        self.norm_q, self.norm_k = RMSNorm(dim), RMSNorm(dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None, freqs: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        ctx = x if context is None else context
        b, s, _ = x.shape
        dt = self.to_v.weight.dtype
        q = self.norm_q(linear(self.to_q, x).float()).view(b, s, self.heads, -1)
        k = self.norm_k(linear(self.to_k, ctx).float()).view(b, ctx.shape[1], self.heads, -1)
        if freqs is not None:
            q, k = apply_rotary(q, *freqs), apply_rotary(k, *freqs)
        v = linear(self.to_v, ctx).view(b, ctx.shape[1], self.heads, -1)
        out = attention(q.to(dt), k.to(dt), v, layout="bshd").flatten(2)
        return linear(self.to_out[0], out)


class Proj(nn.Module):
    def __init__(self, dim: int, out: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(linear(self.proj, x), approximate="tanh")


class FeedForward(nn.Module):
    def __init__(self, dim: int, ffn: int) -> None:
        super().__init__()
        self.net = nn.ModuleList([Proj(dim, ffn), nn.Identity(), nn.Linear(ffn, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(self.net[2], self.net[0](x))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.attn1, self.attn2 = Attention(dim, heads), Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=EPS)  # the affine norm before the cross attention
        self.ffn = FeedForward(dim, ffn)
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(self, x: torch.Tensor, context: torch.Tensor, t_mod: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (self.scale_shift_table.float() + t_mod).chunk(6, dim=1)
        x = x + gate_a * self.attn1(layer_norm(x) * (1 + scale_a) + shift_a, None, freqs)
        x = x + self.attn2(layer_norm(x, self.norm2), context)
        return x + gate_m * self.ffn(layer_norm(x) * (1 + scale_m) + shift_m)


class TextEmbedder(nn.Module):
    def __init__(self, text_dim: int, dim: int) -> None:
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(text_dim, dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear(self.linear_2, F.gelu(linear(self.linear_1, x), approximate="tanh"))


class TimeEmbedder(nn.Module):
    def __init__(self, freq: int, dim: int) -> None:
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(freq, dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return linear32(self.linear_2, F.silu(linear32(self.linear_1, x)))


class Condition(nn.Module):
    def __init__(self, text_dim: int, dim: int, freq: int) -> None:
        super().__init__()
        self.text_embedder, self.time_embedder = TextEmbedder(text_dim, dim), TimeEmbedder(freq, dim)
        self.time_proj = nn.Linear(dim, dim * 6)


class Network(nn.Module):
    """`forward(x [B, C, T], timestep [B], context [B, L, text_dim]) -> [B, C, T]`: the velocity (noise minus clean latent);
    `timestep` is the flow time times 1000."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = c
        dim, self.patch, self.freq = c["dim"], c["patch"], c["freq_dim"]
        self.patch_embedding = nn.Conv1d(c["in_dim"], dim, self.patch, self.patch)
        self.condition_embedder = Condition(c["text_dim"], dim, self.freq)
        self.blocks = nn.ModuleList(Block(dim, c["heads"], c["ffn_dim"]) for _ in range(c["layers"]))
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 2, dim))
        self.proj_out = nn.Linear(dim, c["out_dim"] * self.patch)

    def forward(self, x: torch.Tensor, timestep: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        emb = self.condition_embedder
        t = emb.time_embedder(sinusoidal(self.freq, timestep.reshape(-1)))
        t_mod = linear32(emb.time_proj, F.silu(t)).unflatten(1, (6, -1))
        ctx = emb.text_embedder(context)
        h = self.patch_embedding(x.to(self.patch_embedding.weight.dtype)).transpose(1, 2).float()
        freqs = rotary(h.shape[1], h.device)
        for block in self.blocks:
            h = block(h, ctx, t_mod, freqs)
        shift, scale = (self.scale_shift_table.float() + t.unsqueeze(1)).chunk(2, dim=1)
        out = linear(self.proj_out, layer_norm(h) * (1 + scale) + shift)
        b, f, _ = out.shape
        return out.reshape(b, f, self.patch, -1).permute(0, 3, 1, 2).reshape(b, -1, f * self.patch)


def config_from_shapes(shapes: dict[str, tuple[int, ...]], prefix: str = "") -> dict[str, Any]:
    """The configuration a checkpoint's tensor shapes give. Raises KeyError when a tensor of the layout is missing."""
    s = lambda name: tuple(shapes[prefix + name])  # noqa: E731
    dim, in_dim, patch = s("patch_embedding.weight")
    layers = 1 + max(int(k[len(prefix):].split(".")[1]) for k in shapes if k.startswith(prefix + "blocks."))
    if dim % HEAD_DIM:
        raise ValueError(f"width {dim} is not a multiple of the head size {HEAD_DIM}")
    return {"dim": dim, "in_dim": in_dim, "patch": patch, "layers": layers, "heads": dim // HEAD_DIM,
            "ffn_dim": s("blocks.0.ffn.net.0.proj.weight")[0], "text_dim": s("condition_embedder.text_embedder.linear_1.weight")[1],
            "freq_dim": s("condition_embedder.time_embedder.linear_1.weight")[1], "out_dim": s("proj_out.weight")[0] // patch}


def is_moss_dit(keys) -> str | None:
    """The prefix under which the release's tensors sit (`""`, `model.diffusion_model.`, `transformer.`), or None."""
    for p in ("", "model.diffusion_model.", "diffusion_model.", "transformer."):
        if p + MARKER in keys and p + "blocks.0.attn2.to_q.weight" in keys and p + "patch_embedding.weight" in keys:
            return p
    return None


def build(c: dict[str, Any], state: dict[str, torch.Tensor], dtype: torch.dtype) -> Network:
    """The network of configuration `c`, filled from `state` (prefix stripped): weights in `dtype`, the modulation tables in float32."""
    with torch.device("meta"):
        net = Network(c)
    state = {k: (v.to(torch.float32) if k.endswith("scale_shift_table") else v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"not a MOSS-SoundEffect layout ({len(missing)} missing, {len(unexpected)} unexpected tensors, "
                         f"e.g. {(missing or unexpected)[:3]})")
    return net.eval().requires_grad_(False)


def moss_sigmas(steps: int, shift: float = 5.0) -> list[float]:
    """The release's flow-match schedule (`FlowMatchScheduler(sigma_min=0, extra_one_step=True)`): `steps` sigmas, shifted, the last
    step going to 0."""
    base = torch.linspace(1.0, 0.0, steps + 1)[:-1]
    return (shift * base / (1 + (shift - 1) * base)).tolist()


def seconds_to_frames(seconds: float, rate: float) -> int:
    return max(1, math.ceil(seconds * rate))
