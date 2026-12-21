"""The Direct3D-V3 pixel decoder (ported from DreamTechAI/Direct3D-V3 `direct3d/models/decoder.py`, MIT; see SOURCE.md).

Each token's 512 noisy SDF values get a few channels each; every block modulates them per voxel from the token's
transformer feature, packs the patch into one compact token for windowed attention (the transformer's partitions and
rotary positions), unpacks it and runs a per-voxel MLP. Work outside the attention runs in chunks of 1024 tokens, as in
the release, so the per-voxel modulation never needs memory for all tokens at once.
"""

from __future__ import annotations

import torch
import torch.nn as nn

CHUNK = 1024


class DecoderBlock(nn.Module):
    def __init__(self, cfg, attention, mlp, norm):
        super().__init__()
        ch, z, p3 = cfg.decoder_hidden_size, cfg.hidden_size, cfg.patch_size**3
        self.channels, self.patches = ch, p3
        self.norm1 = norm(ch, elementwise_affine=True)
        self.compact_proj = nn.Linear(p3 * ch, z)
        self.compact_unproj = nn.Linear(z, p3 * ch)
        self.attn1 = attention(z, cfg.num_heads, cfg.qkv_bias, cfg.qk_norm)
        self.norm2 = norm(ch, elementwise_affine=True)
        self.mlp = mlp(ch)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(z, p3 * 6 * ch))

    def forward(self, x: torch.Tensor, y: torch.Tensor, rope, windows) -> torch.Tensor:
        n = x.shape[0]
        compact = x.new_empty(n, self.compact_proj.out_features)
        for start in range(0, n, CHUNK):
            part = slice(start, start + CHUNK)
            mod = self.adaLN_modulation(y[part]).reshape(-1, self.patches, 6, self.channels)
            compact[part] = self.compact_proj(((1 + mod[:, :, 1]) * self.norm1(x[part]) + mod[:, :, 0]).flatten(1))
        attended = self.attn1(compact, rope, windows)
        out = torch.empty_like(x)
        for start in range(0, n, CHUNK):
            part = slice(start, start + CHUNK)
            gate, shift, scale, mlp_gate = self.adaLN_modulation(y[part]).reshape(-1, self.patches, 6, self.channels)[:, :, 2:].unbind(dim=2)
            res = x[part] + gate * self.compact_unproj(attended[part]).reshape(-1, self.patches, self.channels)
            out[part] = res + mlp_gate * self.mlp((1 + scale) * self.norm2(res) + shift)
        return out


class FinalLayer(nn.Module):
    def __init__(self, channels: int, out_channels: int, norm):
        super().__init__()
        self.norm_final = norm(channels, elementwise_affine=False)
        self.linear = nn.Linear(channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm_final(x))


class PixelAttentionDecoder(nn.Module):
    """`forward(x [N, p^3, in], features [N, hidden], rope, windows)` -> `[N, p^3, in]`."""

    def __init__(self, cfg, attention, mlp, norm):
        super().__init__()
        self.input_proj = nn.Linear(cfg.in_channels, cfg.decoder_hidden_size)
        self.res_blocks = nn.ModuleList([DecoderBlock(cfg, attention, mlp, norm) for _ in range(cfg.num_decoder_blocks)])
        self.final_layer = FinalLayer(cfg.decoder_hidden_size, cfg.in_channels, norm)

    def forward(self, x: torch.Tensor, features: torch.Tensor, rope, windows) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.res_blocks:
            x = block(x, features, rope, windows)
        return self.final_layer(x)
