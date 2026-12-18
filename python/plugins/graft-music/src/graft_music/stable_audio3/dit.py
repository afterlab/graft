"""The Stable Audio 3 diffusion transformer and its conditioner weights, as one checkpoint file holds them.

Re-expressed from Stability-AI/stable-audio-3 (MIT, `models/dit.py`, `conditioners.py`) and checked against diffusers'
`StableAudio3DiTModel` (Apache-2.0): rectified flow over the 256-channel SAME latents, adaLN from the duration plus the
timestep, cross attention to the T5Gemma tokens plus one duration token, partial rotary positions, 64 memory tokens,
differential attention, and the per-block local-additive (inpaint) path. Tensor names are the file's (`model.model.*` for
the network, `conditioner.conditioners.*` for the duration embedder and the learned text padding embedding), so a file
loads without renaming; the shapes alone give the configuration.
"""

from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from graft_music.stable_audio3.blocks import TransformerBlock, apply_rotary

DIT_PREFIXES = ("model.model.", "model.diffusion_model.", "diffusion_model.", "")
SECONDS = "conditioner.conditioners.seconds_total."
PADDING = "conditioner.conditioners.prompt.padding_embedding"
MARKER = "transformer.rotary_pos_emb.inv_freq"
MAX_SECONDS = 384.0  # the duration conditioner clamps to 0..384 s
TEXT_TOKENS = 256


class ExpoFeatures(nn.Module):
    """Exponentially spaced Fourier features (no parameters): cos and sin halves."""

    def __init__(self, dim: int, min_freq: float = 0.5, max_freq: float = 10000.0) -> None:
        super().__init__()
        self.dim, self.lo, self.hi = dim, min_freq, max_freq

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().reshape(-1, 1)
        ramp = torch.linspace(0, 1, self.dim // 2, device=t.device, dtype=torch.float32)
        freqs = torch.exp(ramp * (math.log(self.hi) - math.log(self.lo)) + math.log(self.lo))
        args = t * freqs * 2 * math.pi
        return torch.cat([args.cos(), args.sin()], dim=-1)


class LearnedFeatures(nn.Module):
    """`timestep_features.weight [dim/2, 1]`: 2 pi t w, cos and sin halves."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim // 2, 1))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        f = 2 * math.pi * t.float().reshape(-1, 1) @ self.weight.float().T
        return torch.cat([f.cos(), f.sin()], dim=-1)


class LearnedPosition(nn.Module):
    """The learned continuous-time embedding of the older number conditioner (`weights [dim/2]`)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(dim // 2))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().reshape(-1, 1)
        f = t * self.weights.float().reshape(1, -1) * 2 * math.pi
        return torch.cat([t, f.sin(), f.cos()], dim=-1)


class _Embedder(nn.Module):
    def __init__(self, features: int, expo: bool, dim: int = 256) -> None:
        super().__init__()
        self.embedding = nn.Sequential(ExpoFeatures(dim), nn.Linear(dim, features)) if expo else \
            nn.Sequential(LearnedPosition(dim), nn.Linear(dim + 1, features))


class SecondsEmbedder(nn.Module):
    """Seconds (clamped to 0..384, scaled to 0..1) -> a 768-wide vector (the file's `seconds_total` number conditioner)."""

    def __init__(self, features: int, expo: bool) -> None:
        super().__init__()
        self.embedder = _Embedder(features, expo)

    def forward(self, seconds: torch.Tensor) -> torch.Tensor:
        t = seconds.float().clamp(0, MAX_SECONDS) / MAX_SECONDS
        emb = self.embedder.embedding
        return emb[1](emb[0](t).to(emb[1].weight.dtype))


def _mlp(i: int, o: int, bias: bool, mid: int | None = None) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, mid or o, bias=bias), nn.SiLU(), nn.Linear(mid or o, o, bias=bias))


class Body(nn.Module):
    """`transformer.*`: the projections, memory tokens, rotary table, shared adaLN embedder and the blocks."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        e = c["embed_dim"]
        self.project_in = nn.Linear(c["io_channels"], e, bias=False)
        self.project_out = nn.Linear(e, c["io_channels"], bias=False)
        if c["memory_tokens"]:
            self.memory_tokens = nn.Parameter(torch.zeros(c["memory_tokens"], e))
        self.rotary_pos_emb = nn.Module()
        self.rotary_pos_emb.register_buffer("inv_freq", torch.zeros(c["rot_dim"] // 2))
        self.global_cond_embedder = _mlp(e, 6 * e, True, mid=e)
        self.layers = nn.ModuleList(
            TransformerBlock(e, c["dim_heads"], cross_dim=c["cond_embed_dim"], global_cond=True, local_dim=c["local_dim"],
                             norm="rms", differential=c["differential"], qk_norm="rms", qk_eps=1e-6, norm_eps=1e-6,
                             ff_mult=c["ff_mult"], rope=False)
            for _ in range(c["depth"]))


class Dit(nn.Module):
    """The network under `model.model.`: latents `[B, 256, T]`, flow time `[B]` (sigma), context `[B, L, 768]`, duration
    vector `[B, 768]` and an optional local condition `[B, 257, T]` (mask, masked latent) -> velocity `[B, 256, T]`."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = c
        e = c["embed_dim"]
        io = c["io_channels"]
        self.timestep_features = LearnedFeatures(256) if c["learned_time"] else ExpoFeatures(256)
        self.to_timestep_embed = _mlp(256, e, True, mid=e)
        self.to_cond_embed = _mlp(c["cond_dim"], c["cond_embed_dim"], False)
        self.to_global_embed = _mlp(c["global_dim"], e, False)
        self.preprocess_conv = nn.Conv1d(io, io, 1, bias=False)
        self.postprocess_conv = nn.Conv1d(io, io, 1, bias=False)
        self.transformer = Body(c)

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, global_embed: torch.Tensor,
                local: torch.Tensor | None = None) -> torch.Tensor:
        c, body = self.cfg, self.transformer
        dt = x.dtype
        b = x.shape[0]
        ctx = self.to_cond_embed(context.to(dt))
        temb = self.to_timestep_embed(self.timestep_features(t.expand(b)).to(dt))
        mod = body.global_cond_embedder(self.to_global_embed(global_embed.to(dt)) + temb)
        x = self.preprocess_conv(x) + x
        h = body.project_in(x.transpose(1, 2))
        n_mem = c["memory_tokens"]
        if n_mem:
            h = torch.cat([body.memory_tokens.to(dt).unsqueeze(0).expand(b, -1, -1), h], dim=1)
        n = h.shape[1]
        freqs = torch.outer(torch.arange(n, device=x.device, dtype=torch.float32), body.rotary_pos_emb.inv_freq.float())
        freqs = torch.cat((freqs, freqs), dim=-1)
        loc = None if local is None else local.transpose(1, 2).to(dt)
        for layer in body.layers:
            h = layer(h, context=ctx, global_cond=mod, local=loc, freqs=freqs)
        if n_mem:
            h = h[:, n_mem:]
        out = body.project_out(h).transpose(1, 2)
        return self.postprocess_conv(out) + out


class Network(nn.Module):
    """What a checkpoint file holds for the sampler: the DiT (`dit`), the duration embedder (`seconds`) and the learned
    padding embedding that stands in for the unused text positions (`padding_embedding`, absent in some files)."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = c
        self.dit = Dit(c)
        self.seconds = SecondsEmbedder(c["global_dim"], not c["learned_time"])
        if c["padding"]:
            self.padding_embedding = nn.Parameter(torch.zeros(c["cond_dim"]))

    def context(self, text: torch.Tensor, seconds: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attention context `[1, L, 768]` and the duration vector `[1, 768]` for one prompt (`text`: `[n, 768]` real
        tokens): the text padded to 256 positions with the learned embedding (when the file has one), then one duration token."""
        dev, dt = self.seconds.embedder.embedding[1].weight.device, self.seconds.embedder.embedding[1].weight.dtype
        dur = self.seconds(torch.tensor([float(seconds)], device=dev)).to(dt)
        text = text.to(dev, dt) if text.numel() else torch.zeros(0, self.cfg["cond_dim"], device=dev, dtype=dt)
        if self.cfg["padding"] and text.shape[0] < TEXT_TOKENS:
            pad = self.padding_embedding.to(dev, dt).view(1, -1).expand(TEXT_TOKENS - text.shape[0], -1)
            text = torch.cat([text, pad])
        return torch.cat([text, dur], dim=0)[None], dur


# ---- config and weights ----

def prefix_of(keys) -> str:
    for p in DIT_PREFIXES:
        if p + MARKER in keys:
            return p
    raise ValueError("no Stable Audio 3 network (transformer.rotary_pos_emb.inv_freq) in this file")


def config_from_shapes(shapes: dict[str, tuple[int, ...]], prefix: str | None = None) -> dict[str, Any]:
    """The network config from tensor shapes (`prefix`: where the network's tensors sit, found when not given)."""
    p = prefix_of(shapes) if prefix is None else prefix

    def s(k: str) -> tuple[int, ...]:
        return shapes[p + k]

    e = s("to_timestep_embed.0.weight")[0]
    dim_heads = s("transformer.layers.0.self_attn.q_norm.gamma")[0]
    qkv = s("transformer.layers.0.self_attn.to_qkv.weight")[0]
    depth = len({int(m.group(1)) for k in shapes if (m := re.match(re.escape(p) + r"transformer\.layers\.(\d+)\.", k))})
    inner = s("transformer.layers.0.ff.ff.0.proj.weight")[0] // 2
    local = shapes.get(p + "transformer.layers.0.to_local_embed.0.weight")
    mem = shapes.get(p + "transformer.memory_tokens")
    return dict(
        io_channels=s("postprocess_conv.weight")[0], embed_dim=e, dim_heads=dim_heads, depth=depth,
        differential=qkv == 5 * e, cond_dim=s("to_cond_embed.0.weight")[1], cond_embed_dim=s("to_cond_embed.0.weight")[0],
        global_dim=s("to_global_embed.0.weight")[1], ff_mult=inner / e, local_dim=local[1] if local else None,
        memory_tokens=mem[0] if mem else 0, rot_dim=2 * s(MARKER)[0], learned_time=p + "timestep_features.weight" in shapes,
        padding=PADDING in shapes)


def is_network(shapes) -> bool:
    return any(p + MARKER in shapes for p in DIT_PREFIXES)


def map_state(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """File names -> `Network` names (the network under `dit.`, the duration embedder under `seconds.`)."""
    out = {}
    for k, v in state.items():
        if k.startswith(SECONDS):
            out["seconds." + k[len(SECONDS):]] = v
        elif k == PADDING:
            out["padding_embedding"] = v
        elif k.startswith(prefix):
            out["dit." + k[len(prefix):]] = v
    return out


def build(c: dict[str, Any], state: dict[str, torch.Tensor], dtype: torch.dtype, prefix: str) -> Network:
    with torch.device("meta"):
        net = Network(c)
    state = map_state(state, prefix)
    state = {k: (v.to(torch.float32) if k.endswith("inv_freq") else v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}
    missing, unexpected = net.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"not a Stable Audio 3 layout ({len(missing)} missing, {len(unexpected)} unexpected tensors, "
                         f"e.g. {(missing or unexpected)[:3]})")
    return net.eval().requires_grad_(False)


def logsnr_sigmas(steps: int, sigma_max: float = 1.0, logsnr_min: float = -6.2, logsnr_max: float = 2.0) -> list[float]:
    """The release's log-SNR warped schedule: `steps` sigmas from exactly `sigma_max` down (the final 0 is implicit)."""
    t = torch.linspace(sigma_max, 0.0, steps + 1)
    sig = torch.sigmoid(-(logsnr_max - t * (logsnr_max - logsnr_min)))
    sig[0] = sigma_max
    return sig[:-1].tolist()
