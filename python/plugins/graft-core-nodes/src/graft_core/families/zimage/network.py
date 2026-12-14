"""The Z-Image S3-DiT: one single-stream transformer over [image tokens, caption tokens].

Written from the Apache-2.0 reference (Tongyi-MAI/Z-Image; diffusers `ZImageTransformer2DModel`, whose basic-mode forward
this reproduces bit for bit) with the original single-file names: `x_embedder`, `t_embedder.mlp`, `cap_embedder`,
`noise_refiner` (2 blocks with adaLN modulation over the image tokens), `context_refiner` (2 blocks without, over the
caption), `layers` (30 joint blocks), `final_layer`, `x_pad_token` / `cap_pad_token`. Each block: fused `attention.qkv`,
per-head RMS `q_norm` / `k_norm`, 3-axis RoPE (caption index, row, column; theta 256), `attention.out`, SwiGLU
`feed_forward.w1/w2/w3` and sandwich RMS norms; the modulated ones scale the inputs and gate the outputs (tanh).

Sequences: every item's image tokens and caption tokens are padded to a multiple of 32 (pad embeddings replaced by the
learned pad tokens); caption positions run 1..L (pads included), image positions start after them (pads at 0). Items
of different caption lengths share a call with a key mask. Attention goes through `components.attention`, the block
loops through `patches.run_blocks` (hook points `zimage.noise_refiner.block.<i>.post`, `zimage.context_refiner.block.<i>.post`,
`zimage.layers.block.<i>.post`) and `patches.point("zimage.pre_layers")` sees the joint sequence before the main
layers (Fun ControlNet Union adds its hints at these points; the context's extras carry the token layout).

The network takes the reference's time (1 - sigma, scaled by 1000 inside) and returns its output as the reference does
(the negated flow velocity); the family adapter converts both.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from graft_core.components.attention import attention
from graft_core.families.zimage.config import FREQ_DIM, NORM_EPS, ROPE_THETA, SEQ_MULTIPLE, T_SCALE, ZImageConfig
from graft_core.patches import PatchContext, point, run_blocks


def _rms_norm(dim: int, eps: float = NORM_EPS) -> nn.Module:
    from diffusers.models.normalization import RMSNorm

    return RMSNorm(dim, eps=eps)


def _linear_dtype(linear: nn.Module) -> torch.dtype | None:
    weight = getattr(linear, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.is_floating_point():
        return weight.dtype
    return getattr(linear, "compute_dtype", None)


class TimestepEmbedder(nn.Module):
    def __init__(self, out_size: int, mid_size: int, frequency_embedding_size: int = FREQ_DIM):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, mid_size, bias=True), nn.SiLU(), nn.Linear(mid_size, out_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        dtype = _linear_dtype(self.mlp[0])
        return self.mlp(t_freq.to(dtype) if dtype is not None else t_freq)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm = _rms_norm(head_dim)
        self.k_norm = _rms_norm(head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, freqs: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = _rope(q, freqs), _rope(k, freqs)
        out = attention(q, k, v, mask=None if mask is None else mask[:, None, None, :], layout="bshd")
        return self.out(out.flatten(2, 3).to(q.dtype))


def _rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of channels by the complex frequencies `freqs` [B, L, D/2] (float32 math, like the reference)."""
    z = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(z * freqs.unsqueeze(2)).flatten(3).type_as(x)


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ZImageConfig, *, modulation: bool):
        super().__init__()
        dim = cfg.dim
        self.attention = Attention(dim, cfg.heads)
        self.feed_forward = FeedForward(dim, cfg.ffn)
        self.attention_norm1, self.ffn_norm1 = _rms_norm(dim), _rms_norm(dim)
        self.attention_norm2, self.ffn_norm2 = _rms_norm(dim), _rms_norm(dim)
        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = nn.Sequential(nn.Linear(min(dim, cfg.adaln), 4 * dim, bias=True))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None, freqs: torch.Tensor, adaln: torch.Tensor | None = None) -> torch.Tensor:
        if not self.modulation:
            x = x + self.attention_norm2(self.attention(self.attention_norm1(x), mask, freqs))
            return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        scale_msa, gate_msa, scale_mlp, gate_mlp = self.adaLN_modulation(adaln).unsqueeze(1).chunk(4, dim=2)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp
        x = x + gate_msa * self.attention_norm2(self.attention(self.attention_norm1(x) * scale_msa, mask, freqs))
        return x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))


class FinalLayer(nn.Module):
    def __init__(self, dim: int, out: int, adaln: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(dim, out, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(min(dim, adaln), dim, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x) * (1.0 + self.adaLN_modulation(c)).unsqueeze(1))


def rope_freqs(ids: torch.Tensor, axes: tuple[int, ...], theta: float = ROPE_THETA) -> torch.Tensor:
    """Complex RoPE frequencies [N, sum(axes) / 2] for integer positions `ids` [N, 3]: per axis, position times
    theta^(-2i/d) in float64, rounded to float32, as a unit complex number (the reference's precomputed table rows)."""
    parts = []
    for i, d in enumerate(axes):
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
        angles = torch.outer(ids[:, i].to("cpu", torch.float64), inv).float()
        parts.append(torch.polar(torch.ones_like(angles), angles).to(torch.complex64))
    return torch.cat(parts, dim=-1).to(ids.device)


def _grid(f: int, h: int, w: int, start: tuple[int, int, int]) -> torch.Tensor:
    axes = [torch.arange(s, s + n, dtype=torch.int32) for s, n in zip(start, (f, h, w))]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 2)


def _pad(n: int) -> int:
    return (-n) % SEQ_MULTIPLE


class ZImageDiT(nn.Module):
    def __init__(self, cfg: ZImageConfig):
        super().__init__()
        self.cfg = cfg
        dim, p = cfg.dim, cfg.patch
        self.x_embedder = nn.Linear(p * p * cfg.in_channels, dim, bias=True)
        self.final_layer = FinalLayer(dim, p * p * cfg.in_channels, cfg.adaln)
        self.noise_refiner = nn.ModuleList([Block(cfg, modulation=True) for _ in range(cfg.refiners)])
        self.context_refiner = nn.ModuleList([Block(cfg, modulation=False) for _ in range(cfg.refiners)])
        self.t_embedder = TimestepEmbedder(min(dim, cfg.adaln), cfg.t_mid)
        self.cap_embedder = nn.Sequential(_rms_norm(cfg.cap_dim), nn.Linear(cfg.cap_dim, dim, bias=True))
        self.x_pad_token = nn.Parameter(torch.zeros((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.zeros((1, dim)))
        self.layers = nn.ModuleList([Block(cfg, modulation=True) for _ in range(cfg.layers)])

    @property
    def dtype(self) -> torch.dtype:
        return self.x_pad_token.dtype

    def _sequence(self, feats: list[torch.Tensor], pads: list[int], ids: list[torch.Tensor], token: torch.Tensor):
        """Pad tokens in, RoPE frequencies, batch padding and the key mask (None when every item has the same length)."""
        out = []
        for f, n in zip(feats, pads):
            if n:
                f = torch.cat([f[: len(f) - n], token.to(f.dtype).expand(n, -1)], dim=0)
            out.append(f)
        lengths = [len(f) for f in out]
        freqs = [rope_freqs(i.to(out[0].device), self.cfg.axes_dims) for i in ids]
        batch = pad_sequence(out, batch_first=True, padding_value=0.0)
        freqs = pad_sequence(freqs, batch_first=True, padding_value=0.0)[:, : batch.shape[1]]
        mask = None
        if len(set(lengths)) > 1:
            mask = torch.zeros((len(out), max(lengths)), dtype=torch.bool, device=batch.device)
            for i, n in enumerate(lengths):
                mask[i, :n] = True
        return batch, freqs, mask, lengths

    def forward(self, x: torch.Tensor, t: torch.Tensor, caps: list[torch.Tensor], ctx: PatchContext | None = None) -> torch.Tensor:
        """`x` [B, C, H, W] latents, `t` [B] reference time (1 - sigma), `caps` one [L_i, cap_dim] caption per item.
        Returns the reference's output [B, C, H, W] (float in the compute dtype)."""
        cfg, p = self.cfg, self.cfg.patch
        b, c, h, w = x.shape
        ht, wt = h // p, w // p
        ctx = ctx or PatchContext()
        adaln = self.t_embedder(t * T_SCALE).type_as(x)

        # Captions: padded to a multiple of 32 by repeating the last token (then replaced by the pad token), positions 1..L'.
        cap_pads = [_pad(len(cp)) for cp in caps]
        cap_feats = [torch.cat([cp, cp[-1:].expand(n, -1)]) if n else cp for cp, n in zip(caps, cap_pads)]
        cap_lens = [len(cp) for cp in cap_feats]
        cap_ids = [_grid(n, 1, 1, (1, 0, 0)) for n in cap_lens]

        # Image tokens: 2x2 patches (row, column, channel order), padded to a multiple of 32, positions after the caption.
        patches = x.view(b, c, ht, p, wt, p).permute(0, 2, 4, 3, 5, 1).reshape(b, ht * wt, p * p * c)
        n_img = ht * wt
        img_pad = _pad(n_img)
        img_feats, img_ids = [], []
        for i in range(b):
            tokens = patches[i]
            ids = _grid(1, ht, wt, (cap_lens[i] + 1, 0, 0))
            if img_pad:
                tokens = torch.cat([tokens, tokens[-1:].expand(img_pad, -1)])
                ids = torch.cat([ids, torch.zeros((img_pad, 3), dtype=torch.int32)])
            img_feats.append(tokens)
            img_ids.append(ids)

        x_lens = [len(f) for f in img_feats]
        emb = self.x_embedder(torch.cat(img_feats, dim=0)).split(x_lens, dim=0)
        hidden, x_freqs, x_mask, _ = self._sequence(list(emb), [img_pad] * b, img_ids, self.x_pad_token)
        layout = {"image_tokens": n_img, "image_lengths": x_lens, "caption_lengths": cap_lens, "grid": (ht, wt), "adaln": adaln}
        ctx.extras.update(layout)
        hidden = run_blocks("zimage.noise_refiner", hidden, ctx, self.noise_refiner,
                            lambda blk, hs, _i: blk(hs, x_mask, x_freqs, adaln))

        caps_emb = self.cap_embedder(torch.cat(cap_feats, dim=0)).split(cap_lens, dim=0)
        cap_hidden, cap_freqs, cap_mask, _ = self._sequence(list(caps_emb), cap_pads, cap_ids, self.cap_pad_token)
        cap_hidden = run_blocks("zimage.context_refiner", cap_hidden, ctx, self.context_refiner,
                                lambda blk, hs, _i: blk(hs, cap_mask, cap_freqs))

        joint = [torch.cat([hidden[i, : x_lens[i]], cap_hidden[i, : cap_lens[i]]]) for i in range(b)]
        joint_freqs = [torch.cat([x_freqs[i, : x_lens[i]], cap_freqs[i, : cap_lens[i]]]) for i in range(b)]
        lengths = [len(j) for j in joint]
        unified = pad_sequence(joint, batch_first=True, padding_value=0.0)
        freqs = pad_sequence(joint_freqs, batch_first=True, padding_value=0.0)
        mask = None
        if len(set(lengths)) > 1:
            mask = torch.zeros((b, max(lengths)), dtype=torch.bool, device=unified.device)
            for i, n in enumerate(lengths):
                mask[i, :n] = True
        ctx.extras.update(joint_lengths=lengths, joint_mask=mask, joint_freqs=freqs)
        unified = point("zimage.pre_layers", unified, ctx)
        unified = run_blocks("zimage.layers", unified, ctx, self.layers, lambda blk, hs, _i: blk(hs, mask, freqs, adaln))

        out = self.final_layer(unified, adaln)[:, :n_img]
        return out.reshape(b, ht, wt, p, p, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, h, w)
